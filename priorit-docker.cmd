@echo off
rem Runs priorit from its Docker image (Windows).
rem Usage: priorit-docker.cmd [--mount DIRECTORY] [--data-mount DIRECTORY] <priorit arguments>
rem --mount: directory of the input and output files, the current directory by default.
rem --data-mount: directory of the model and HMM profiles, the Docker volume "priorit-data"
rem by default.
setlocal
set "PRIORIT_WORK_MOUNT=%cd%"
set "PRIORIT_DATA_MOUNT=priorit-data"
set "PRIORIT_ARGUMENTS="
:read_launcher_options
if "%~1"=="--mount" goto set_work_mount
if "%~1"=="--data-mount" goto set_data_mount
goto collect_arguments
:set_work_mount
set "PRIORIT_WORK_MOUNT=%~f2"
shift
shift
goto read_launcher_options
:set_data_mount
set "PRIORIT_DATA_MOUNT=%~f2"
shift
shift
goto read_launcher_options
:collect_arguments
if "%~1"=="" goto run_priorit
set PRIORIT_ARGUMENTS=%PRIORIT_ARGUMENTS% %1
shift
goto collect_arguments
:run_priorit
docker run --rm --init -v "%PRIORIT_DATA_MOUNT%:/data" -v "%PRIORIT_WORK_MOUNT%:/work" priorit %PRIORIT_ARGUMENTS%
