@echo off
REM Optional: runs steps 1-5 of README.md in one go (after the one-time setup in README step 0).
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Do README step 0 first & pause & exit /b 1)
python ml\kb_build_gt.py || goto :fail
python ml\colony_prepare.py || goto :fail
python ml\colony_train.py 4 || goto :fail
python ml\kb_seg_train.py 40 || goto :fail
python ml\colony_eval.py || goto :fail
python ml\kb_eval.py || goto :fail
echo ALL DONE & pause & exit /b 0
:fail
echo A step failed - see the messages above. & pause & exit /b 1
