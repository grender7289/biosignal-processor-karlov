# app.py
"""Точка входа REST API сервера обработки биосигналов (FastAPI).

Содержит только описание маршрутов и валидацию входных данных;
вся математика — в signal_processor.py, константы — в config.py.
"""
import re
from typing import Optional

import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import config
from signal_processor import process_biosignal

app = FastAPI(
    title="Universal Bio-Signal Processing Server",
    description="REST API для фильтрации и извлечения параметров "
                "физиологических сигналов (вариант 6: ЭКГ, R-пики, "
                "индекс триангулярности, ЧСС).",
)


# ------------------------------------------- Единый формат ответов-ошибок
@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request, exc):
    return JSONResponse(status_code=exc.status_code,
                        content={"status": "error", "detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    return JSONResponse(status_code=422,
                        content={"status": "error",
                                 "detail": jsonable_errors(exc)})


def jsonable_errors(exc: RequestValidationError) -> list:
    """Краткое описание ошибок валидации query/form-параметров."""
    return [f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
            for e in exc.errors()]


# ---------------------------------------------------------------- Маршруты
@app.get("/", summary="Проверка работоспособности сервера")
async def root():
    return {"status": "success", "message": "Server is running",
            "docs": "/docs"}


@app.post("/analyze", summary="Обработать загруженный файл сигнала")
async def analyze_signal(
    file: UploadFile = File(
        ..., description="Файл .txt или .csv с отсчётами ЭКГ "
                         "(одно число на строку или несколько столбцов)"),
    fs: float = Query(config.DEFAULT_FS, gt=0,
                      description="Частота дискретизации сигнала, Гц"),
    column: int = Query(0, ge=0,
                        description="Номер столбца с сигналом "
                                    "(с нуля), если в файле их несколько"),
    lowcut: Optional[float] = Query(
        None, gt=0, description=f"Нижняя частота среза, Гц "
                                f"(по умолчанию {config.FILTER_LOW_HZ})"),
    highcut: Optional[float] = Query(
        None, gt=0, description=f"Верхняя частота среза, Гц "
                                f"(по умолчанию {config.FILTER_HIGH_HZ})"),
    order: Optional[int] = Query(
        None, ge=1, le=10,
        description=f"Порядок фильтра (по умолчанию {config.FILTER_ORDER})"),
):
    # Валидация расширения файла
    if not (file.filename or "").lower().endswith(config.ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail="Неверный формат файла. Разрешены только .txt и .csv")

    # Чтение и разбор файла
    try:
        contents = await file.read()
        lines = contents.decode("utf-8-sig").strip().splitlines()
        raw_signal = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            cells = [c for c in re.split(r"[;,\s]+", line) if c]
            raw_signal.append(float(cells[column]))
        if not raw_signal:
            raise ValueError("Файл пуст или не содержит числовых данных")
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Ошибка при парсинге файла: {str(e)}")

    # Запуск конвейера обработки биосигналов
    try:
        analysis_result = process_biosignal(
            raw_signal, fs=fs, lowcut=lowcut, highcut=highcut, order=order)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {"status": "success", "fs": fs, **analysis_result}


if __name__ == "__main__":
    uvicorn.run("app:app", host=config.HOST, port=config.PORT, reload=True)
