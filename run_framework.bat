@echo off
REM requires: src\data\calibrated_twin.json (python src\digital_twin.py) ; real_runs.csv optional (adds Teacher/Tiny rows)
python framework\train_es.py || exit /b 1
python framework\evaluate.py
