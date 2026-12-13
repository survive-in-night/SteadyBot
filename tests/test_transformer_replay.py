import pytest
from steadybot.training.mjlab_pipeline.delta_actor import DeltaActor
import torch
from tensordict import TensorDict
from rsl_rl.utils import split_and_pad_trajectories
from steadybot.training.mjlab_pipeline.transformer import RecurrentTransformer


@pytest.mark.parametrize("actor_cls",[RecurrentTransformer,DeltaActor])
def test_replay_log_probability_across_reset_and_context_boundary(actor_cls):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    x = torch.randn(24, 3, 53)
    obs = TensorDict({"actor": x}, batch_size=(24, 3))
    model = actor_cls(obs[0], {"actor": ["actor"]}, "actor", 8,
        distribution_cfg={"class_name":"GaussianDistribution","init_std":0.2})
    dones = torch.zeros(24,3,dtype=torch.bool)
    dones[7,1] = True
    # Rollout starts with history carried across the previous PPO segment.
    for _ in range(5):
        model(obs[0])
    initial = model.memory.clone()
    actions, logs = [], []
    for t in range(24):
        action = model(obs[t], stochastic_output=True)
        actions.append(action.detach())
        logs.append(model.get_output_log_prob(action).detach())
        model.reset(dones[t])
    padded, masks = split_and_pad_trajectories(obs, dones)
    blank = torch.zeros_like(initial[:, 1:2])
    state = torch.cat((initial[:,:2], blank, initial[:,2:]), dim=1)
    model(padded, masks=masks, hidden_state=state, stochastic_output=True)
    actual = model.get_output_log_prob(torch.stack(actions))
    torch.testing.assert_close(actual, torch.stack(logs), atol=2e-5, rtol=2e-5)
    actual.mean().backward()
    assert model.blocks[0].qkv.weight.grad.abs().sum() > 0

@pytest.mark.parametrize("actor_cls",[RecurrentTransformer,DeltaActor])
def test_export_replays_memory_across_episodes(tmp_path,actor_cls):
    from steadybot.domain.motion import DEFAULT_MORPHOLOGY
    from steadybot.training.mjlab_pipeline.exporter import export_transformer_checkpoint
    x = torch.zeros(1,53)
    actor = actor_cls(TensorDict({"actor":x},batch_size=[1]), {"actor":["actor"]},
        "actor",8,hidden_dims=(128,128),activation="tanh",
        distribution_cfg={"class_name":"GaussianDistribution","init_std":.2})
    result = export_transformer_checkpoint("Mjlab-Stand-Flat-SteadyBot",tmp_path/"test.pt",tmp_path/"policy.onnx",
        {"actor_state_dict":actor.state_dict(),"infos":{"morphology_hash":DEFAULT_MORPHOLOGY.schema_hash}},42)
    assert result["parity_max_abs_error"] < 1e-5

def test_delta_chunk_matches_reference_with_carried_state_and_gradients():
    from steadybot.training.mjlab_pipeline.delta_actor import DeltaBlock
    block = DeltaBlock()
    x = torch.randn(24, 3, 64, requires_grad=True)
    state = torch.randn(3,4,16,16)
    a, ha = block(x,state)
    b, hb = block(x,state,chunked=True)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(ha,hb)
    torch.testing.assert_close(torch.autograd.grad(a.sum()+ha.sum(),x)[0],
                               torch.autograd.grad(b.sum()+hb.sum(),x)[0],atol=2e-5,rtol=2e-5)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA FP16 actor")
def test_delta_cuda_fp16_replay_and_fp32_memory():
    torch.manual_seed(19)
    x = torch.randn(24,16,53,device="cuda")
    data = TensorDict({"actor":x},batch_size=[24,16])
    model = DeltaActor(data[0],{"actor":["actor"]},"actor",8,
        distribution_cfg={"class_name":"GaussianDistribution","init_std":.05}).cuda()
    with torch.no_grad():
        actions, logs = [], []
        for t in range(24):
            action = model(data[t],stochastic_output=True)
            actions.append(action)
            logs.append(model.get_output_log_prob(action))
    assert model.memory.dtype == torch.float32
    model(data,masks=torch.ones(24,16,dtype=torch.bool,device="cuda"),stochastic_output=True)
    actual = model.get_output_log_prob(torch.stack(actions))
    # FP16 GEMMs can accumulate differently for batched vs one-step projections.
    torch.testing.assert_close(actual,torch.stack(logs),atol=.02,rtol=.001)
    actual.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

@pytest.mark.parametrize("backend", ["torch", "fused", "graph"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transformer rollout")
def test_transformer_cache_actions_and_ppo_state(backend):
    torch.manual_seed(42)
    obs = TensorDict({"actor": torch.randn(3, 53, device="cuda")}, batch_size=[3])
    ref, fast = [RecurrentTransformer(obs, {"actor": ["actor"]}, "actor", 8,
                 hidden_dims=(128,128), activation="tanh").cuda() for _ in range(2)]
    with torch.no_grad():
        for block in ref.blocks:
            block.relative_bias.uniform_(-1, 1)
        fast.load_state_dict(ref.state_dict())
    ref.cache_backend = "reference"
    fast.cache_backend = backend
    with torch.inference_mode():
        for step in range(512):
            obs["actor"].normal_()
            if step in (5, 37, 238):
                dones = torch.tensor([False, True, False], device="cuda")
                for actor in (ref, fast):
                    actor.reset(dones)
            if step == 99:
                snapshot = fast.get_hidden_state()
                for actor in (ref, fast):
                    actor.reset(hidden_state=snapshot.clone())
            if step == 300:
                for actor in (ref, fast):
                    actor.blocks[0].qkv.weight.mul_(0.85)
            if step == 45:
                before = fast.get_hidden_state()
                copy = before.clone()
            torch.testing.assert_close(fast(obs), ref(obs), atol=.002, rtol=.002)
            if step == 45:
                assert torch.equal(before, copy)
            if step % 32 == 0:
                torch.testing.assert_close(fast.get_hidden_state(), ref.get_hidden_state(),
                                           atol=.002, rtol=.002)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transformer rollout")
def test_graph_rollout_replays_with_gradients_after_weight_update():
    torch.manual_seed(7)
    obs = TensorDict({"actor": torch.randn(24, 3, 53, device="cuda")}, batch_size=(24, 3), device="cuda")
    model = RecurrentTransformer(obs[0], {"actor": ["actor"]}, "actor", 8,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2}).cuda()
    model.cache_backend = "graph"
    dones = torch.zeros(24, 3, dtype=torch.bool, device="cuda")
    dones[7, 1] = True
    with torch.inference_mode():
        for _ in range(5):
            model(obs[0])
        initial = model.get_hidden_state()
        actions, logs = [], []
        for t in range(24):
            action = model(obs[t], stochastic_output=True)
            actions.append(action)
            logs.append(model.get_output_log_prob(action))
            model.reset(dones[t])
    padded, masks = split_and_pad_trajectories(obs, dones)
    state = torch.cat((initial[:, :2], torch.zeros_like(initial[:, 1:2]), initial[:, 2:]), dim=1)
    model(padded, masks=masks, hidden_state=state, stochastic_output=True)
    actual = model.get_output_log_prob(torch.stack(actions))
    torch.testing.assert_close(actual, torch.stack(logs), atol=.02, rtol=.001)
    actual.mean().backward()
    torch.optim.SGD(model.parameters(), lr=.001).step()
    with torch.no_grad():
        state = model.get_hidden_state()
        fast = model(obs[0])
        model.reset(hidden_state=state)
        model.cache_backend = "reference"
        torch.testing.assert_close(fast, model(obs[0]), atol=.002, rtol=.002)

@pytest.mark.parametrize("world_replay", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
def test_start_context_replay_matches_dense_ppo_across_world_resets(world_replay, invalid):
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from steadybot.training.mjlab_pipeline.ppo_returns import SteadyBotPPO

    torch.set_num_threads(1)
    def train(compact):
        torch.manual_seed(45)
        obs = TensorDict({"actor": torch.randn(4, 9)}, batch_size=[4])
        groups = {"actor": ["actor"], "critic": ["actor"]}
        actor = RecurrentTransformer(obs, groups, "actor", 2, hidden_dims=[8],
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2})
        critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
        storage = RolloutStorage("rl", 4, 6, obs, [2])
        algo = SteadyBotPPO(actor, critic, storage, num_learning_epochs=2, num_mini_batches=2,
                            learning_rate=3e-5 if world_replay else 1e-3)
        algo.staged_pursuit = True
        algo.replay_initial_context = compact
        if compact and world_replay:
            algo.enable_world_replay()
        with torch.inference_mode():
            for _ in range(3):
                actor(obs)
            for t in range(6):
                algo.act(obs)
                done = torch.tensor([t == 1, False, t in (0, 3), t == 5])
                obs = TensorDict({"actor": torch.randn(4, 9)}, batch_size=[4])
                extras = {"invalid_physics": done & invalid}
                algo.process_env_step(obs, torch.randn(4), done, extras)
            algo.compute_returns(obs)
        algo.update()
        if compact:
            assert storage.saved_hidden_state_a is None
        return actor.state_dict(), critic.state_dict()
    dense, compact = train(False), train(True)
    torch.testing.assert_close(compact, dense, rtol=2e-5, atol=2e-6)


def test_world_replay_matches_padded_log_probs_and_gradients():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    x = torch.randn(24, 4, 9)
    obs = TensorDict({"actor": x}, batch_size=(24, 4))
    actor = RecurrentTransformer(obs[0], {"actor": ["actor"]}, "actor", 2, hidden_dims=[8],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2})
    dones = torch.zeros(24, 4, 1, dtype=torch.uint8)
    dones[[0, 1, 7, 23], 1] = 1
    dones[14, 3] = 1
    state = torch.randn(32, 4, actor.width + 1)
    state[0, :, -1] = torch.tensor([16, 8, 0, 4])
    actions = torch.randn(24, 4, 2)
    padded, masks = split_and_pad_trajectories(obs, dones)
    context = state.new_zeros(32, masks.size(1), actor.width + 1)
    context[:, [0, 1, 5, 6]] = state
    actor(padded, masks=masks, hidden_state=context, stochastic_output=True)
    expected = actor.get_output_log_prob(actions)
    gradients = torch.autograd.grad(expected.mean(), tuple(actor.parameters()))
    actor.replay_worlds(obs, state, dones)
    actual = actor.get_output_log_prob(actions)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.mean(), tuple(actor.parameters())), gradients)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA PPO replay")
def test_graph_replay_matches_eager_across_filtered_rollout():
    from types import SimpleNamespace
    from rsl_rl.storage import RolloutStorage
    from steadybot.training.mjlab_pipeline.ppo_returns import ObjectiveCritic, ObjectivePPO

    def train(capture):
        torch.manual_seed(48)
        obs = TensorDict({"actor": torch.randn(8, 9, device="cuda")}, batch_size=[8], device="cuda")
        groups = {"actor": ["actor"], "critic": ["actor"]}
        actor = RecurrentTransformer(obs, groups, "actor", 2, hidden_dims=[8],
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": .2}).cuda()
        actor.cache_backend = "graph"
        critic = ObjectiveCritic(obs, groups, "critic", 1, hidden_dims=[8], objectives=2,
                                 obs_normalization=True).cuda()
        storage = RolloutStorage("rl", 8, 6, obs, [2], device="cuda")
        algo = ObjectivePPO(actor, critic, storage, num_learning_epochs=4, num_mini_batches=2,
                            learning_rate=2e-5, device="cuda")
        rates = torch.zeros(8, 2, device="cuda")
        manager = SimpleNamespace(active_terms=["a", "b"], _step_reward=rates, _scale_by_dt=True)
        algo.configure_objectives(SimpleNamespace(reward_manager=manager, step_dt=.02),
                                  {"x": ["a"], "y": ["b"]}, ["x", "x", "y", "y"])
        algo.staged_pursuit = algo.replay_initial_context = True
        algo.enable_world_replay(capture=capture)
        for i in range(4):
            with torch.inference_mode():
                for t in range(6):
                    algo.act(obs)
                    rates.normal_()
                    done = (torch.arange(8, device="cuda") == t)
                    obs = TensorDict({"actor": torch.randn(8, 9, device="cuda") + i},
                                     batch_size=[8], device="cuda")
                    # Exercise both graph -> filtered and filtered -> graph
                    # within one epoch, including reuse of captured gradients.
                    bad = done & (((i == 1) & (t == 1)) | ((i == 2) & (t == 5)))
                    algo.process_env_step(obs, rates.sum(1) * .02, done, {"invalid_physics": bad})
                algo.compute_returns(obs)
            stats = algo.update()
            with torch.no_grad():
                actor.distribution.std_param.clamp_(min=.07)
            assert torch.isfinite(actor.output_std.mean())
            assert stats["optimizer_steps_x"] == stats["optimizer_steps_y"] == 4
        if capture:
            assert algo.replay_graph.graph is not None
        return actor.state_dict(), critic.state_dict(), stats

    torch.testing.assert_close(train(False), train(True), rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA masked returns")
@pytest.mark.parametrize("per_batch", [True, False])
def test_masked_returns_match_cpu(per_batch):
    from types import SimpleNamespace
    from steadybot.training.mjlab_pipeline.ppo_returns import masked_returns
    torch.manual_seed(413)
    shape = (96, 128, 1)
    values, rewards = torch.randn(shape), torch.randn(shape)
    valid = torch.rand(shape) > .06
    valid[:, 1] = False
    dones = (torch.rand(shape) < .07).byte()
    bootstrap = torch.randn(128, 1)
    def run(device):
        st = SimpleNamespace(values=values.to(device), rewards=rewards.to(device),
                             dones=dones.to(device), returns=torch.empty(shape, device=device),
                             advantages=torch.empty(shape, device=device))
        masked_returns(st, valid.to(device), bootstrap.to(device), .99, .95, per_batch)
        return st.returns.cpu(), st.advantages.cpu()
    torch.testing.assert_close(run("cuda"), run("cpu"), equal_nan=True, atol=5e-6, rtol=1e-5)
