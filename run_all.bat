@echo off
REM Full pipeline. Run from the project root after placing the 3 dataset folders and installing requirements.
python src\digital_twin.py || exit /b 1
if not exist src\models_saved\teacher_rgat.pt python -u run_teacher.py || exit /b 1
python -u evaluate_teacher.py
python real_validation.py
