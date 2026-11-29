@echo off
setlocal
cd /d "%~dp0"

where pdflatex >nul 2>nul
if errorlevel 1 (
  echo.
  echo [ERROR] No se encontro pdflatex en el PATH.
  echo Instala MiKTeX, por ejemplo:
  echo   winget install --id MiKTeX.MiKTeX -e --accept-source-agreements --accept-package-agreements
  echo Luego abre una terminal nueva y vuelve a ejecutar este script.
  echo.
  exit /b 1
)

echo Generando figuras...
"..\.venv\Scripts\python.exe" generar_figuras.py

echo.
echo Compilando informe (main.pdf)...
pdflatex -interaction=nonstopmode -halt-on-error main.tex
if errorlevel 1 exit /b %errorlevel%
pdflatex -interaction=nonstopmode -halt-on-error main.tex
if errorlevel 1 exit /b %errorlevel%

echo.
echo Compilando diapositivas (presentacion.pdf)...
pdflatex -interaction=nonstopmode -halt-on-error presentacion.tex
if errorlevel 1 exit /b %errorlevel%
pdflatex -interaction=nonstopmode -halt-on-error presentacion.tex
if errorlevel 1 exit /b %errorlevel%

echo.
echo Listo: main.pdf y presentacion.pdf en esta carpeta.
endlocal
