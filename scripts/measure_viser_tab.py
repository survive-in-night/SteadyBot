"""Measure a real Chromium tab connected to the viewer under test."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

from websockets.sync.client import connect


def measure_tab(url, output, stop):
    browser = next((p for p in (
        Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe",
    ) if p.exists()), None)
    if browser is None:
        raise RuntimeError("Chromium is required for the Viser tab benchmark")
    samples = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        proc = subprocess.Popen([str(browser), "--headless=new", "--enable-unsafe-swiftshader", "--remote-debugging-port=0",
                                 f"--user-data-dir={profile}", "--window-size=1280,800",
                                 "--disable-background-timer-throttling", "--no-first-run", url],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port_file = Path(profile) / "DevToolsActivePort"
            deadline = time.monotonic() + 30
            while not port_file.exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Chromium debugging endpoint did not start")
                time.sleep(.1)
            port = port_file.read_text().splitlines()[0]
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                page = next(tab for tab in json.load(response) if tab["type"] == "page")
            with connect(page["webSocketDebuggerUrl"], open_timeout=10) as socket:
                index = 0
                while not stop.is_set():
                    index += 1
                    expression = """new Promise(resolve => {
                      let start = performance.now(), count = 0;
                      function tick(t) {
                        count++;
                        if (t-start < 1000) return requestAnimationFrame(tick);
                        const info = document.querySelector('[data-steadybot-timestamp]');
                        resolve({tab_fps:count*1000/(t-start), canvas:!!document.querySelector('canvas'),
                                 age_s:info ? Date.now()/1000-Number(info.dataset.steadybotTimestamp) : null,
                                 total_steps:info ? Number(info.dataset.steadybotStep) : null});
                      } requestAnimationFrame(tick);
                    })"""
                    socket.send(json.dumps(dict(id=index, method="Runtime.evaluate",
                        params=dict(expression=expression, awaitPromise=True, returnByValue=True))))
                    while True:
                        msg = json.loads(socket.recv(timeout=10))
                        if msg.get("id") == index:
                            break
                    if "error" in msg:
                        if "context" in msg["error"]["message"].lower():
                            continue  # Chromium replaced the initial about:blank document.
                        raise RuntimeError(msg["error"])
                    value = msg["result"]["result"]["value"]
                    if value["canvas"] and value["age_s"] is not None:
                        samples.append(value)
                        output.write_text(json.dumps(samples), encoding="utf-8")
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    return samples
