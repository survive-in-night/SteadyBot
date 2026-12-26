package io.steady.bench;

import static org.junit.Assert.*;

import java.nio.file.*;
import org.junit.Test;

public class BenchmarkTest {
  @Test
  public void recurrentInputsAndModelsAreBundled() throws Exception {
    Path dir = Paths.get("src/main/assets");
    // A source checkout can build the UI before the user exports a policy.
    org.junit.Assume.assumeTrue(
        "Local policy export required", Files.exists(dir.resolve("policy.onnx")));
    assertEquals(540L * (60 + 8) * Float.BYTES, Files.size(dir.resolve("test.bin")));
    assertEquals(131L * 128 * Float.BYTES, Files.size(dir.resolve("weight.bin")));
    for (String name :
        new String[] {
          "policy",
          "htp8",
          "htp16",
          "htpu16",
          "htpfp16",
          "htprelax",
          "lean",
          "head",
          "tail",
          "fast",
          "fold",
          "front",
          "back",
          "h32",
          "h64",
          "h96",
          "h128"
        }) assertTrue(name, Files.size(dir.resolve(name + ".onnx")) > 0);
  }

  @Test
  public void deadlineIsStrictlyGreaterThanTwentyMilliseconds() {
    long[] times = new long[100];
    java.util.Arrays.fill(times, 500000);
    times[0] = 20000001;
    times[1] = 20000000;
    String stats = new Bench("", "", null).stats(times);
    assertTrue(stats, stats.contains("p99 20000.0"));
    assertTrue(stats, stats.endsWith(">20ms 1"));
  }
}
