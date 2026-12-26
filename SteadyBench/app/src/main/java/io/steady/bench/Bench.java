package io.steady.bench;

import ai.onnxruntime.*;
import android.os.*;
import android.util.Log;
import android.view.*;
import android.widget.*;
import java.nio.*;
import java.util.*;
import java.util.concurrent.*;

public class Bench {
  volatile boolean stop;
  OrtEnvironment env;
  final String lib, dir, modeName;

  Bench(String lib, String dir, String mode) {
    this.lib = lib;
    this.dir = dir;
    modeName = mode;
  }

  void show(String s) {
    System.out.println(s);
  }

  java.io.InputStream open(String n) throws Exception {
    return new java.io.FileInputStream(dir + "/" + n);
  }

  // device.ps1 passes the asset directory and optionally a mode. A trailing quick
  // argument requests a short run instead of the paced test.
  public static void main(String[] args) {
    new Bench(args[0], args[0], args.length > 1 ? args[1] : null).run(args.length == 2);
  }

  void run(boolean paced) {
    try {
      android.system.Os.setenv("ADSP_LIBRARY_PATH", lib + ";/vendor/lib/rfsa/adsp;/dsp", true);
      env = OrtEnvironment.getEnvironment();
      for (String mode :
          paced
              ? new String[] {modeName == null ? "htp8" : modeName}
              : modeName != null
                  ? modeName.split(",")
                  : new String[] {
                    "htp8",
                    "htp16",
                    "htpu16",
                    "htpfp16",
                    "CPU",
                    "CPU-fold",
                    "head",
                    "lean",
                    "layer",
                    "strict",
                    "Htp",
                    "Htp-fold",
                    "Gpu"
                  }) {
        if (stop) break;
        show(mode + " …");
        try {
          if (mode.equals("precision")) {
            for (String tag : new String[] {"htp8", "htp16", "htpu16", "htpfp16"}) {
              if (stop) break;
              show(tag);
              try {
                allHTP(tag, false);
              } catch (OrtException ex) {
                show(tag + " · Не удалось выполнить граф целиком на NPU. " + ex.getMessage());
              }
            }
          } else if (mode.startsWith("htp")) allHTP(mode, paced);
          else if (mode.equals("lean") || mode.startsWith("head"))
            split(128, true, paced, mode.startsWith("head"));
          else if (mode.equals("layer")) layers();
          else policy(mode, paced);
        } catch (Exception e) {
          Log.e("SteadyErr", mode, e);
          String msg = e.toString();
          show(msg.substring(Math.max(0, msg.length() - 300)));
        }
      }
      show(stop ? "Остановлено" : "Готово");
    } catch (Throwable e) {
      show(e.toString());
    }
  }

  byte[] asset(String n) throws Exception {
    try (java.io.InputStream i = open(n)) {
      byte[] a = new byte[i.available()];
      new java.io.DataInputStream(i).readFully(a);
      return a;
    }
  }

  OrtSession session(String name, String mode, boolean profile) throws Exception {
    try (OrtSession.SessionOptions o = new OrtSession.SessionOptions()) {
      o.setIntraOpNumThreads(1);
      // Keep explicit quantization boundaries intact for the HTP graph compiler.
      if (name.startsWith("htp")) o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT);
      if (!mode.startsWith("CPU")) {
        Map<String, String> q = new HashMap<>();
        boolean gpu = mode.equals("Gpu");
        q.put("backend_path", lib + "/libQnn" + (gpu ? "Gpu" : "Htp") + ".so");
        if (!gpu) {
          q.put("htp_performance_mode", "burst");
          q.put("enable_htp_fp16_precision", "1");
        }
        if (name.startsWith("h")) q.put("offload_graph_io_quantization", "0");
        // Require full offload for dedicated accelerator graphs. Diagnostic traces
        // and the general policy comparison can expose unsupported CPU partitions.
        if (!mode.equals("trace") && (mode.equals("strict") || !name.equals("policy")))
          o.addConfigEntry("session.disable_cpu_ep_fallback", "1");
        o.addQnn(q);
      }
      if (profile) o.enableProfiling(dir + "/" + mode);
      return env.createSession(
          asset(
              (mode.endsWith("-fold")
                      ? "fold"
                      : name.equals("policy") && !mode.startsWith("CPU") ? "fast" : name)
                  + ".onnx"),
          o);
    }
  }

  FloatBuffer buf(int n) {
    return ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
  }

  // Half.toHalf produces the raw bits required by the ONNX FLOAT16 buffer.
  @android.annotation.SuppressLint("HalfFloat")
  void allHTP(String mode, boolean paced) throws Exception {
    boolean diagnostic = mode.equals("htpfp16diag");
    boolean trace = mode.endsWith("trace");
    String model = mode.replace("trace", "").replace("diag", "");
    // The state holds 528 rows of keys and values plus 512 history-validity flags.
    int size = 536 * 64;
    boolean half = model.equals("htpfp16"),
        signed = model.equals("htp16"),
        small = model.equals("htp8");
    OnnxJavaType type =
        small
            ? OnnxJavaType.UINT8
            : half ? OnnxJavaType.FLOAT16 : signed ? OnnxJavaType.INT16 : OnnxJavaType.FLOAT;
    int width = small ? 1 : half || signed ? 2 : 4;
    ByteBuffer input = ByteBuffer.allocateDirect(width * 60).order(ByteOrder.nativeOrder());
    ByteBuffer action = ByteBuffer.allocateDirect(width * 8).order(ByteOrder.nativeOrder());
    ByteBuffer m = ByteBuffer.allocateDirect(width * size).order(ByteOrder.nativeOrder());
    ByteBuffer n = ByteBuffer.allocateDirect(width * size).order(ByteOrder.nativeOrder());
    // Initialize keys and values to real zero. Invalid history uses the lowest
    // representable code for the mask penalty of -6.
    for (int i = 0; i < size; i++) {
      boolean valid = i < 528 * 64;
      if (small) m.put(i, (byte) (valid ? 128 : 0));
      else if (signed) m.putShort(i * 2, (short) (valid ? 0 : -32768));
      else if (half) m.putShort(i * 2, android.util.Half.toHalf(valid ? 0f : -6f));
      else m.putFloat(i * 4, valid ? 0f : -6f);
    }
    float[] test = new float[540 * 68];
    ByteBuffer.wrap(asset("test.bin")).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(test);
    try (OrtSession s = session(model, trace || diagnostic ? "trace" : "strict", true);
        OnnxTensor a = OnnxTensor.createTensor(env, input, new long[] {1, 60}, type);
        OnnxTensor b = OnnxTensor.createTensor(env, action, new long[] {1, 8}, type);
        OnnxTensor c = OnnxTensor.createTensor(env, m, new long[] {536, 64}, type);
        OnnxTensor d = OnnxTensor.createTensor(env, n, new long[] {536, 64}, type)) {
      // Alternate the two state buffers. Each output becomes the next input without
      // overwriting data still needed by the current step.
      var in = List.of(Map.of("x", a, "state", c), Map.of("x", a, "state", d));
      var out = List.of(Map.of("y", b, "next", d), Map.of("y", b, "next", c));
      long[] times = new long[paced ? 30000 : 1000];
      long next = 0;
      int late = 0;
      float err = 0;
      float[] peak = new float[8];
      double mse = 0, motorSSE = 0, angleSSE = 0;
      float[] commands = new float[8];
      int changes = 0;
      for (int i = 0; i < times.length + 540 && !stop; i++) {
        if (paced && i >= 540) {
          if (i == 540) next = System.nanoTime();
          while (!stop && System.nanoTime() < next) {}
          // Advance the absolute deadline to avoid accumulating timing drift.
          next += 20000000;
        }
        // Each record contains 60 observations and eight reference commands.
        // Repeat the inputs after warm-up while keeping the recurrent state alive.
        int pos = i % 540 * 68;
        long start = System.nanoTime();
        for (int j = 0; j < 60; j++) {
          float x = test[pos + j];
          if (small) input.put(j, (byte) Math.min(255, Math.max(0, 128 + Math.round(x * 16))));
          else if (signed)
            input.putShort(2 * j, (short) Math.min(32767, Math.max(-32768, Math.round(x * 4096))));
          else if (half) input.putShort(2 * j, android.util.Half.toHalf(x));
          else input.putFloat(4 * j, x);
        }
        s.run(in.get(i % 2), out.get(i % 2)).close();
        for (int j = 0; j < 8; j++) {
          float v =
              small
                  ? ((action.get(j) & 255) - 128) * 5f / 128
                  : signed
                      ? action.getShort(j * 2) * 5f / 32768
                      : half
                          ? android.util.Half.toFloat(action.getShort(j * 2))
                          : action.getFloat(j * 4);
          if (!Float.isFinite(v)) throw new ArithmeticException("Invalid action");
          if (v != commands[j]) changes++;
          commands[j] = v;
        }
        long done = System.nanoTime();
        if (i == 0) {
          // Profile the first warm-up step only. A single QNN partition can contain
          // many hardware operations. Reject CPU fallback before reporting strict timings.
          String path = s.endProfiling();
          String json = new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(path)));
          int cpu = json.split("CPUExecutionProvider", -1).length - 1;

          int kernels = 0;
          org.json.JSONArray events = new org.json.JSONArray(json);
          for (int e = 0; e < events.length(); e++) {
            org.json.JSONObject event = events.optJSONObject(e);
            if (event != null
                && "Node".equals(event.optString("cat"))
                && "QNNExecutionProvider".equals(event.getJSONObject("args").optString("provider")))
              kernels++;
          }
          show("HTP profile QNN=" + kernels + " CPU=" + cpu);
          if (trace) {
            show(path);
            return;
          }
          new java.io.File(path).delete();
          if (diagnostic) show("FP16 diagnostic only · CPU fallback");
          else if (cpu != 0 || kernels != 1)
            throw new IllegalStateException("Profile check failed");
        }
        // The reference starts from empty memory, so compare only the first pass.
        // Wheel channels 2 and 6 use Nm. The six joint angles use radians.
        if (i < 540) {
          for (int j = 0; j < 8; j++) {
            float diff = commands[j] - test[pos + 60 + j];
            peak[j] = Math.max(peak[j], Math.abs(diff));
            err = Math.max(err, Math.abs(diff));
            mse += diff * diff;
            if (j == 2 || j == 6) motorSSE += diff * diff;
            else angleSSE += diff * diff;
          }
        } else {
          times[i - 540] = done - start;
          if (paced && done > next) late++;
          if (paced && (i - 539) % 3000 == 0)
            show(
                (i - 539)
                    + " / 30000 • late "
                    + late
                    + " "
                    + stats(Arrays.copyOfRange(times, i - 3539, i - 539)));
        }
      }
      if (!stop) {
        if (changes == 0) throw new IllegalStateException("Нет изменений на выходе");
        show("RMSE rad=" + Math.sqrt(angleSSE / 3240) + " Nm=" + Math.sqrt(motorSSE / 1080));
        show("Макс. ошибка по 8 каналам\n" + Arrays.toString(peak));
        show(
            mode
                + " Δ "
                + err
                + " RMSE "
                + Math.sqrt(mse / 4320)
                + " • "
                + stats(times)
                + "\n<1 мс: "
                + Arrays.stream(times).filter(t -> t < 1000000).count()
                + " / "
                + times.length
                + (paced ? " • пропусков: " + late : ""));
      }
    }
  }

  void policy(String mode, boolean paced) throws Exception {
    FloatBuffer data =
        ByteBuffer.wrap(asset("test.bin")).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
    float[] test = new float[data.remaining()];
    data.get(test);
    FloatBuffer x = buf(60), y = buf(8);
    String out = "joint_position_rad_wheel_torque_nm";
    if (!mode.startsWith("CPU")) {
      try (OrtSession s = session("policy", mode, true);
          OnnxTensor a = OnnxTensor.createTensor(env, x, new long[] {1, 60});
          OnnxTensor m = OnnxTensor.createTensor(env, buf(33792), new long[] {528, 1, 64});
          OnnxTensor l = OnnxTensor.createTensor(env, new long[] {0});
          OrtSession.Result r = s.run(Map.of("observation", a, "memory", m, "length", l))) {
        String path = s.endProfiling();
        String json = new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(path)));
        int count = json.split("QNNExecutionProvider", -1).length - 1;
        show("QNN: " + count + " • CPU: " + (json.split("CPUExecutionProvider", -1).length - 1));
        new java.io.File(path).delete();
        if (count == 0) return;
      }
    }
    try (OrtSession s = session("policy", mode, false);
        OnnxTensor a = OnnxTensor.createTensor(env, x, new long[] {1, 60});
        OnnxTensor b = OnnxTensor.createTensor(env, y, new long[] {1, 8});
        OnnxTensor m = OnnxTensor.createTensor(env, buf(33792), new long[] {528, 1, 64});
        OnnxTensor n = OnnxTensor.createTensor(env, buf(33792), new long[] {528, 1, 64});
        OnnxTensor l = OnnxTensor.createTensor(env, new long[] {0});
        OnnxTensor k = OnnxTensor.createTensor(env, new long[] {0})) {
      var in =
          List.of(
              Map.of("observation", a, "memory", m, "length", l),
              Map.of("observation", a, "memory", n, "length", k));
      var outputs =
          List.of(
              Map.of(out, b, "next_memory", n, "next_length", k),
              Map.of(out, b, "next_memory", m, "next_length", l));
      long[] times = new long[paced ? 30000 : mode.startsWith("CPU") ? 2000 : 500];
      float err = 0;
      long next = 0;
      for (int i = 0; i < times.length + 540 && !stop; i++) {
        if (i == 10 && System.nanoTime() - next > 300000000L) {
          show("Слишком медленно, >30 мс");
          return;
        }
        if (i == 0) next = System.nanoTime();
        if (i == 540) next = System.nanoTime();
        if (i >= 540 && paced) {
          java.util.concurrent.locks.LockSupport.parkNanos(next - System.nanoTime());
          next += 20000000;
        }
        int pos = i % 540 * 68;
        long t = System.nanoTime();
        x.clear();
        x.put(test, pos, 60);
        x.rewind();
        try (OrtSession.Result r = s.run(in.get(i % 2), outputs.get(i % 2))) {
          for (int j = 0; j < 8; j++) {
            float v = y.get(j);
            if (!Float.isFinite(v)) throw new ArithmeticException();
            if (i < 540) err = Math.max(err, Math.abs(v - test[pos + 60 + j]));
          }
        }
        if (i >= 540) times[i - 540] = System.nanoTime() - t;
        if (paced && i % 3000 == 2999) show(i + " шагов");
      }
      if (!stop) show(mode + " Δ " + err + "  " + stats(times));
    }
  }

  // Sort the samples in place after measurement. Input is ns and the report uses microseconds.
  String stats(long[] t) {
    Arrays.sort(t);
    return String.format(
        Locale.US,
        "мкс · p50 %.1f / p99 %.1f / max %.1f / >20ms %d",
        t[t.length / 2] / 1e3,
        t[(t.length * 99 - 1) / 100] / 1e3,
        t[t.length - 1] / 1e3,
        Arrays.stream(t).filter(v -> v > 20000000).count());
  }

  void layers() throws Exception {
    for (int cut : new int[] {128, 96, 64, 32, 0}) {
      if (stop) return;
      try {
        split(cut, false, false, false);
      } catch (Exception e) {
        show("MLP " + cut + " " + e);
      }
    }
  }

  void split(int cut, boolean lean, boolean paced, boolean head) throws Exception {
    int width = head ? 8 : 128;
    int count = head ? 8 : cut;
    String key = "/base/mlp/mlp.0/";
    FloatBuffer x = buf(60), y = buf(8), features = buf(131), result = buf(width);
    ByteBuffer q = ByteBuffer.allocateDirect(131),
        r = ByteBuffer.allocateDirect(Math.max(1, count));
    float[] test = new float[540 * 68];
    ByteBuffer.wrap(asset("test.bin")).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(test);
    try (OrtSession front = session(lean ? "lean" : "front", "CPU", false);
        OrtSession back = session(head ? "tail" : "back", "CPU", false);
        OrtSession h = cut == 0 ? null : session(head ? "head" : "h" + cut, "strict", false);
        Projection gpu = cut == 128 ? null : new Projection(asset("weight.bin"), cut);
        OnnxTensor a = OnnxTensor.createTensor(env, x, new long[] {1, 60});
        OnnxTensor b = OnnxTensor.createTensor(env, y, new long[] {1, 8});
        OnnxTensor m = OnnxTensor.createTensor(env, buf(33792), new long[] {528, 1, 64});
        OnnxTensor n = OnnxTensor.createTensor(env, buf(33792), new long[] {528, 1, 64});
        OnnxTensor l = OnnxTensor.createTensor(env, new long[] {0});
        OnnxTensor k = OnnxTensor.createTensor(env, new long[] {0});
        OnnxTensor u = OnnxTensor.createTensor(env, features, new long[] {1, 131});
        OnnxTensor v = OnnxTensor.createTensor(env, result, new long[] {1, width});
        OnnxTensor z = OnnxTensor.createTensor(env, q, new long[] {1, 131}, OnnxJavaType.UINT8);
        OnnxTensor o =
            OnnxTensor.createTensor(
                env, r, new long[] {1, Math.max(1, count)}, OnnxJavaType.UINT8)) {
      var in =
          List.of(
              Map.of("observation", a, "memory", m, "length", l),
              Map.of("observation", a, "memory", n, "length", k));
      var outputs =
          List.of(
              Map.of(key + "Clip_output_0", u, "next_memory", n, "next_length", k),
              Map.of(key + "Clip_output_0", u, "next_memory", m, "next_length", l));
      var tail =
          Map.of("observation", a, head ? "/base/Tanh_1_output_0" : key + "MatMul_output_0", v);
      var out = Map.of("joint_position_rad_wheel_torque_nm", b);
      long next = 0;
      int late = 0;
      var htpInputs = Map.of("x", z);
      var htpOutputs = Map.of("y", o);
      long[] t = new long[paced ? 30000 : 500], layer = new long[t.length];
      float err = 0;
      for (int i = 0; i < 540 + t.length && !stop; i++) {
        if (paced && i >= 540) {
          if (i == 540) next = System.nanoTime();
          if ("head-active".equals(modeName)) {
            while (!stop && System.nanoTime() < next) {
              /* opt-in busy wait for latency tests */
            }
          } else
            while (next > System.nanoTime())
              java.util.concurrent.locks.LockSupport.parkNanos(next - System.nanoTime());
          next += 20000000;
        }
        long start = System.nanoTime();
        int pos = i % 540 * 68;
        x.clear();
        x.put(test, pos, 60);
        x.rewind();
        front.run(in.get(i % 2), outputs.get(i % 2)).close();
        long mid = System.nanoTime();
        // Submit the high output channels to the GPU before the blocking HTP call.
        // Read them back only after the low channels are ready.
        if (gpu != null) gpu.launch(features);
        if (h != null) {
          for (int j = 0; j < 131; j++) q.put(j, (byte) (features.get(j) + 128));
          try (OrtSession.Result hr = h.run(htpInputs, htpOutputs)) {
            ByteBuffer bb = r;
            for (int j = 0; j < count; j++)
              result.put(j, ((bb.get(j) & 255) - 128) * (head ? 1f / 128 : 512f));
          }
        }
        if (gpu != null) gpu.collect(result);
        long end = System.nanoTime();
        back.run(tail, out).close();
        if (i < 540) {
          for (int j = 0; j < 8; j++) err = Math.max(err, Math.abs(y.get(j) - test[pos + 60 + j]));
          if (!Float.isFinite(err)) throw new ArithmeticException("Invalid output");
        } else {
          long done = System.nanoTime();
          if (paced && done > next) late++;

          t[i - 540] = done - start;
          layer[i - 540] = end - mid;
          if (paced && (i - 539) % 3000 == 0) {
            int steps = i - 539;
            show(
                steps
                    + " / 30000 • late "
                    + late
                    + " • "
                    + stats(Arrays.copyOfRange(t, steps - 3000, steps)));
          }
        }
      }
      if (!stop) {
        Arrays.sort(layer);
        show(
            (head ? "Head ×3 " : lean ? "Lean " : "")
                + (paced ? "late " + late + " " : "")
                + "HTP "
                + cut
                + " / GPU "
                + (128 - cut)
                + " • MLP "
                + layer[layer.length / 2] / 1000
                + " мкс • Δ "
                + err
                + " • "
                + stats(t));
      }
    }
  }
}
