param([switch]$Init,[switch]$BigCores,[ValidatePattern("^[a-zA-Z0-9,-]*( quick)?$")][string]$Mode="")
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$d="/data/local/tmp/steadybench10000"
adb shell mkdir -p $d
if ($LASTEXITCODE) {throw "Device unavailable"}
if ($Init) {
 adb push app/build/intermediates/merged_native_libs/debug/mergeDebugNativeLibs/out/lib/arm64-v8a/. $d/
 if ($LASTEXITCODE) {throw "Native library transfer failed"}
 adb push app/src/main/assets/. $d/
 if ($LASTEXITCODE) {throw "Asset transfer failed"}
}
adb push app/build/outputs/apk/debug/app-debug.apk $d/bench.apk
if ($LASTEXITCODE) {throw "APK transfer failed"}
# On the POCO X6, f0 requests cores 4 through 7 for the host thread only.
$launch = if ($BigCores) { "taskset f0 app_process" } else { "app_process" }
adb shell "LD_LIBRARY_PATH=$d ADSP_LIBRARY_PATH=$d CLASSPATH=$d/bench.apk $launch / io.steady.bench.Bench $d $Mode"
