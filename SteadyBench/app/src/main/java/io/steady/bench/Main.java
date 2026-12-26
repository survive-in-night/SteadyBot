package io.steady.bench;

import android.app.Activity;
import android.content.*;
import android.graphics.*;
import android.os.Bundle;
import android.util.Log;
import android.view.*;
import android.widget.*;
import java.util.*;

public class Main extends Activity {
  TextView log, status;
  Spinner picker;
  ScrollView scroll;
  Bench bench;
  Thread worker;
  // Keep these IDs in the same order as R.array.modes. A null ID runs the full suite.
  final String[] modes = {
    "htp8",
    "htp16",
    "htpu16",
    "htpfp16",
    "precision",
    null,
    "lean",
    "head-active",
    "head",
    "layer",
    "Htp",
    "Htp-fold",
    "strict",
    "Gpu",
    "CPU",
    "CPU-fold"
  };

  int dp(int n) {
    return Math.round(n * getResources().getDisplayMetrics().density);
  }

  void show(String s) {
    Log.i("Steady", s);
    runOnUiThread(
        () -> {
          if (isDestroyed()) return;
          status.setText(s.length() < 36 ? s : "Измерение…");
          log.append(s + "\n\n");
          scroll.post(() -> scroll.fullScroll(View.FOCUS_DOWN));
        });
  }

  public void onCreate(Bundle b) {
    super.onCreate(b);
    setContentView(R.layout.activity_main);
    LinearLayout box = findViewById(R.id.root);

    // Apply system bar insets to the original margins on every resize.
    // Adding to the current padding would grow the margins after rotation.
    box.setOnApplyWindowInsetsListener(
        (v, i) -> {
          v.setPadding(
              dp(18),
              i.getSystemWindowInsetTop() + dp(16),
              dp(18),
              i.getSystemWindowInsetBottom() + dp(12));
          return i;
        });
    picker = findViewById(R.id.mode);
    // Start with signed W8A16, the default for the 50 Hz stability test.
    picker.setSelection(1);
    Button quick = findViewById(R.id.quick);
    Button slow = findViewById(R.id.longRun);
    Button stop = findViewById(R.id.stop);
    // Quick runs measure back-to-back calls. Paced runs schedule one step every 20 ms.
    quick.setOnClickListener(v -> start(false));
    slow.setOnClickListener(v -> start(true));
    // Let the worker close its own native sessions after the current inference returns.
    stop.setOnClickListener(
        v -> {
          if (bench != null) bench.stop = true;
        });
    status = findViewById(R.id.status);
    scroll = findViewById(R.id.scroll);
    log = findViewById(R.id.results);
    Button copy = findViewById(R.id.copy);
    copy.setOnClickListener(
        v ->
            getSystemService(ClipboardManager.class)
                .setPrimaryClip(ClipData.newPlainText("SteadyBench", log.getText())));

    // ADB can start a benchmark directly. Consume the flag once so recreation does not repeat it.
    // Source-only checkouts do not include the local model bundle.
    try (java.io.InputStream ignored = getAssets().open("test.bin")) {
      // Opening the asset also works when Android compresses it in the APK.
    } catch (java.io.IOException missing) {
      quick.setEnabled(false);
      slow.setEnabled(false);
      stop.setEnabled(false);
      status.setText(R.string.missing_model);
      log.setText(R.string.export_hint);
      return;
    }

    if (getIntent().hasExtra("run")) {
      getIntent().removeExtra("run");
      start(getIntent().getBooleanExtra("long", false));
    }
  }

  protected void onDestroy() {
    if (bench != null) bench.stop = true;
    super.onDestroy();
  }

  void start(boolean paced) {
    // Concurrent runs would compete for the same accelerator and distort latency.
    if (worker != null && worker.isAlive()) return;
    String mode = modes[picker.getSelectedItemPosition()];
    if (getIntent().hasExtra("mode")) {
      mode = getIntent().getStringExtra("mode");
      int selected = Arrays.asList(modes).indexOf(mode);
      if (selected >= 0) picker.setSelection(selected);
      getIntent().removeExtra("mode");
    }
    // Comparison modes switch models. Use a single graph for the entire ten-minute run.
    if (paced && (mode == null || "layer".equals(mode) || "precision".equals(mode))) {
      mode = "htp16";
      picker.setSelection(1);
    }
    log.setText("Δ — макс. отклонение от ONNX на 540 шагах. Время в мкс.\n\n");
    getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    // The command-line runner reads files from disk. In the activity the same runner
    // opens packaged assets and forwards progress to the UI thread.
    bench =
        new Bench(getApplicationInfo().nativeLibraryDir, getFilesDir().toString(), mode) {
          void show(String s) {
            Main.this.show(s);
          }

          java.io.InputStream open(String n) throws Exception {
            return getAssets().open(n);
          }
        };
    // Keep compilation and inference off the UI thread. Release the screen-on flag
    // even if the driver rejects a model.
    worker =
        new Thread(
            () -> {
              try {
                bench.run(paced);
              } finally {
                runOnUiThread(
                    () -> getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON));
              }
            });
    worker.start();
  }
}
