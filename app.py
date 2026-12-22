# app.py
"""Точка входа REST API сервера обработки биосигналов (FastAPI)."""
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
import uvicorn

import config
from signal_processor import process_biosignal

app = FastAPI(
    title="Universal Bio-Signal Processing Server",
    description="REST API для фильтрации и извлечения параметров "
                "физиологических сигналов.",
)


@app.post("/analyze", summary="Обработать загруженный файл сигнала")
async def analyze_signal(
    file: UploadFile = File(
        ..., description="Файл .txt или .csv с отсчётами сигнала "
                         "(одно число на строку)"),
    fs: float = Query(config.DEFAULT_FS,
                      description="Частота дискретизации сигнала, Гц"),
):
    # Валидация расширения файла
    if not (file.filename or "").lower().endswith(config.ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail="Неверный формат файла. Разрешены только .txt и .csv")

    try:
        contents = await file.read()
        lines = contents.decode("utf-8").strip().splitlines()
        raw_signal = [float(line.strip()) for line in lines if line.strip()]
        if not raw_signal:
            raise ValueError("Файл пуст или не содержит числовых данных")
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Ошибка при парсинге файла: {str(e)}")

    analysis_result = process_biosignal(raw_signal, fs=fs)
    return {"status": "success", "fs": fs, **analysis_result}


if __name__ == "__main__":
    uvicorn.run("app:app", host=config.HOST, port=config.PORT, reload=True)
