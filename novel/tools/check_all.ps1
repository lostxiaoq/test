# 单章一键检查（Windows PowerShell）
# 用法：powershell -ExecutionPolicy Bypass -File novel/tools/check_all.ps1 -N 23
param([Parameter(Mandatory=$true)][int]$N)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$nn = "{0:D3}" -f $N
$outline = "novel/02_大纲/细纲/第${nn}章.md"
$body = Get-ChildItem "novel/03_正文/第${nn}章_*.md" -ErrorAction SilentlyContinue | Select-Object -First 1
"== 细纲"
if (Test-Path $outline) { python novel/tools/chapter_check.py --outline $outline } else { "缺少 $outline" }
if (-not $body) { "缺少正文 第${nn}章_*.md"; exit 1 }
$rel = "novel/03_正文/" + $body.Name
"== deslop"
python novel/tools/deslop.py $rel
"== chapter_check"
python novel/tools/chapter_check.py $rel
"== voice_check（全书违规汇总）"
python novel/tools/voice_check.py | Select-String "超长|禁词|声线违规"
"== 本章台词（按识别出的说话人）"
python novel/tools/voice_check.py --dump | ForEach-Object {
  if ($_ -match "^== (.+)：") { $who = $Matches[1] }
  elseif ($_ -match "第${nn}章") { "$who | $($_.Trim())" }
}
