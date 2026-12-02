@echo off
setlocal
cd /d "%~dp0"
set "PY=D:\soft\Anaconda3\python.exe"
set "XLSX=%~dp0data_ori\2026_ori_data_new.xlsx"

echo [1/5] Opening raw data in Excel...
start "" "C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE" "%XLSX%"

echo [2/5] Waiting 30s for Excel to load (paste new data now if any)...
timeout /t 30 /nobreak >nul

echo [3/5] Saving workbook via Excel COM automation...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok=$false; for ($i=1; $i -le 5 -a -not $ok; $i++) { try { $x=[Runtime.InteropServices.Marshal]::GetActiveObject('Excel.Application'); $x.DisplayAlerts=$false; $wb=$x.Workbooks | Where-Object { $_.Name -eq '2026_ori_data_new.xlsx' }; if ($wb) { $wb.Save(); $wb.Close($false); $ok=$true; Write-Output ('SAVED_AND_CLOSED try=' + $i) } else { Write-Output ('WB_NOT_OPEN try=' + $i); $ok=$true; break } } catch { Write-Output ('RETRY ' + $i + ': ' + $_.Exception.Message); Start-Sleep -Seconds 10 } } if (-not $ok) { Write-Output 'SAVE_FAILED_AFTER_RETRIES' }"
timeout /t 3 /nobreak >nul

echo [4/5] Feature rebuild and prediction chain (30/32/38/40/41/42/43/44)...
if not exist "%PY%" ( echo [ERROR] Anaconda python not found & pause & exit /b 1 )
%PY% -X utf8 -W ignore "model_new\30_新版原始数据_特征构建.py"
%PY% -X utf8 -W ignore "model_new\30_新版原始数据_特征构建.py" --horizon 10
%PY% -X utf8 -W ignore "model_new\30_新版原始数据_特征构建.py" --horizon 15
%PY% -X utf8 -W ignore "model_new\30_新版原始数据_特征构建.py" --horizon 20
%PY% -X utf8 -W ignore "model_new\32_派生特征增强.py"
%PY% -X utf8 -W ignore "model_new\38_无买卖行为_特征构建.py"
%PY% -X utf8 "model_new\40_最新时点预测.py"
%PY% -X utf8 "model_new\41_大模型信息修正.py"
%PY% -X utf8 "model_new\42_主要因子与LLM解读.py"
%PY% -X utf8 "model_new\43_导出PDF.py"
%PY% -X utf8 "model_new\44_信号对账.py"

echo [5/5] Updating bond_show panel data...
%PY% -X utf8 "bond_show\export_ori_data.py"
echo Done. Latest report: data_new\out\时点预测曲线.html and dated PDF.
pause