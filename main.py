
import os
import re
import json
import uuid
import asyncio
import tempfile
import subprocess
import traceback
import time
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from google import genai
from google.genai import types

app = FastAPI()
jobs = {}
BASE_DIR = Path(__file__).resolve().parent

MODEL = "gemini-2.5-flash"
CHUNK = 360
MAX_VIDEO_SIZE = 1024 * 1024 * 1024


def update(job_id, message, percent=None, **extra):
    if job_id not in jobs:
        return

    jobs[job_id]["message"] = message

    if percent is not None:
        jobs[job_id]["percent"] = max(0, min(100, percent))

    jobs[job_id].update(extra)

    print(f"[{job_id}] {message}", flush=True)


def cmd(args, timeout=600):
    p = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout
    )

    if p.returncode:
        raise RuntimeError(
            "FFmpeg error: " + p.stderr[-3000:]
        )

    return p.stdout.strip()


def duration(path):
    result = cmd([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ])

    value = float(result)

    if value <= 0:
        raise ValueError("Не удалось определить длительность видео")

    return value


def parse_json(text):
    text = re.sub(r"```(?:json)?|```", "", text).strip()

    match = re.search(r"\{.*\}", text, re.S)

    if not match:
        raise ValueError("Gemini не вернул JSON")

    return json.loads(match.group())


def analyze_part(client, path, prompt, part_duration, count, job_id, part_num, total_parts):
    update(
        job_id,
        f"Загружаю часть {part_num}/{total_parts} в Gemini...",
        5 + int(55 * (part_num - 1) / total_parts)
    )

    uploaded = client.files.upload(
        file=str(path),
        config=types.UploadFileConfig(
            mime_type="video/mp4"
        )
    )

    try:
        for attempt in range(180):
            state = getattr(uploaded, "state", None)
            state_name = getattr(state, "name", str(state)).upper()

            if "ACTIVE" in state_name:
                break

            if "FAILED" in state_name:
                raise RuntimeError("Gemini не смог обработать видеофайл")

            update(
                job_id,
                f"Gemini обрабатывает часть {part_num}/{total_parts}...",
                5 + int(55 * (part_num - 1) / total_parts)
            )

            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)

        else:
            raise TimeoutError("Gemini слишком долго обрабатывает файл")

        video = types.Part.from_uri(
            file_uri=uploaded.uri,
            mime_type=uploaded.mime_type or "video/mp4"
        )

        instruction = f"""
Ты анализируешь стрим для ClipHunter.

Изучи видео и аудио:
- События на экране и игровой контекст.
- Речь и услышанные слова.
- Интонации, крики, смех и реакции.
- Неожиданные звуки и события.
- Смешные ситуации, фейлы и эмоциональные моменты.

Запрос пользователя: {prompt}

Найди до {count} лучших моментов.
Не выдумывай события и реплики.
Таймкоды указывай в секундах от начала этого фрагмента.
В speech укажи услышанную речь или описание звука.

Длительность фрагмента: {part_duration} секунд.

Верни только JSON:
{{
 "clips": [
  {{
   "start": 12.5,
   "end": 25.0,
   "reason": "Причина выбора",
   "speech": "Речь или звук"
  }}
 ]
}}
"""

        update(
            job_id,
            f"Анализирую изображение и звук: часть {part_num}/{total_parts}",
            5 + int(55 * (part_num - 1) / total_parts)
        )

        result = client.models.generate_content(
            model=MODEL,
            contents=[video, instruction],
            config=types.GenerateContentConfig(
                temperature=0.15,
                response_mime_type="application/json",
                max_output_tokens=10000
            )
        )

        if not result.text:
            raise RuntimeError("Gemini вернул пустой ответ")

        return parse_json(result.text)

    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception as e:
            print("Не удалось удалить временный файл Gemini:", e, flush=True)


async def process(job_id, source, work, key, prompt, count, clip_length):
    try:
        update(job_id, "Запускаю обработку видео...", 2)

        client = genai.Client(api_key=key)

        update(job_id, "Определяю длительность видео...", 3)

        total = await asyncio.to_thread(duration, source)

        if total < clip_length:
            raise ValueError("Видео короче заданной длительности")

        total_parts = int((total + CHUNK - 1) // CHUNK)

        update(
            job_id,
            f"Видео: {total:.1f} сек. Подготавливаю {total_parts} частей...",
            4
        )

        parts = []
        offset = 0

        while offset < total:
            length = min(CHUNK, total - offset)
            path = work / f"part_{len(parts)}.mp4"

            update(
                job_id,
                f"Подготовка видео: часть {len(parts)+1}/{total_parts}",
                4 + int(5 * offset / total)
            )

            await asyncio.to_thread(cmd, [
                "ffmpeg", "-y",
                "-ss", str(offset),
                "-i", str(source),
                "-t", str(length),
                "-map", "0:v:0",
                "-map", "0:a?",
                "-vf", "fps=2,scale='min(1280,iw)':-2",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "28",
                "-c:a", "aac",
                "-b:a", "96k",
                "-movflags", "+faststart",
                str(path)
            ])

            actual = await asyncio.to_thread(duration, path)

            parts.append((path, offset, actual))
            offset += length

        candidates = []

        for i, (path, start_offset, part_duration) in enumerate(parts):
            data = await asyncio.to_thread(
                analyze_part,
                client,
                path,
                prompt,
                part_duration,
                count,
                job_id,
                i + 1,
                len(parts)
            )

            for item in data.get("clips", []):
                try:
                    start = float(item["start"])
                    end = float(item["end"])

                    if start < 0 or end <= start or start >= part_duration:
                        continue

                    absolute = start_offset + start
                    absolute = max(0, min(absolute, total - clip_length))

                    candidates.append({
                        "start": absolute,
                        "reason": str(item.get("reason", "")),
                        "speech": str(item.get("speech", ""))
                    })

                except (ValueError, KeyError, TypeError):
                    continue

        if not candidates:
            raise ValueError("Gemini не нашёл подходящих моментов")

        candidates.sort(key=lambda x: x["start"])

        unique = []

        for item in candidates:
            if all(
                abs(item["start"] - old["start"]) > clip_length * 0.6
                for old in unique
            ):
                unique.append(item)

        if len(unique) > count:
            step = (len(unique) - 1) / max(1, count - 1)
            selected = [
                unique[round(i * step)]
                for i in range(count)
            ]
        else:
            selected = unique

        selected.sort(key=lambda x: x["start"])

        update(job_id, "Создаю отдельные клипы...", 70)

        clips = []

        for i, item in enumerate(selected):
            start = max(0, min(item["start"], total - clip_length))

            output = work / f"clip_{i}.mp4"

            update(
                job_id,
                f"Нарезка клипов: {i+1}/{len(selected)}",
                70 + int(15 * i / len(selected))
            )

            await asyncio.to_thread(cmd, [
                "ffmpeg", "-y",
                "-ss", f"{start:.6f}",
                "-i", str(source),
                "-t", f"{clip_length:.6f}",
                "-map", "0:v:0",
                "-map", "0:a?",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "21",
                "-c:a", "aac",
                "-b:a", "160k",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(output)
            ])

            clips.append(output)

            item["start"] = round(start, 3)
            item["end"] = round(start + clip_length, 3)
            item["duration"] = clip_length

        update(job_id, "Склеиваю MP4...", 90)

        concat = work / "concat.txt"

        concat.write_text(
            "".join(
                f"file '{p.as_posix()}'\n"
                for p in clips
            ),
            encoding="utf-8"
        )

        final = work / "ClipHunter.mp4"

        await asyncio.to_thread(cmd, [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "21",
            "-c:a", "aac",
            "-b:a", "160k",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(final)
        ])

        if not final.exists() or final.stat().st_size == 0:
            raise RuntimeError("Итоговый MP4 не создан")

        jobs[job_id].update({
            "status": "done",
            "message": "Готово! Видео собрано.",
            "percent": 100,
            "clips": selected,
            "output": str(final)
        })

        print(f"[{job_id}] COMPLETE", flush=True)

    except Exception as e:
        traceback.print_exc()

        jobs[job_id].update({
            "status": "error",
            "message": str(e)[:2000],
            "percent": 0
        })

        print(f"[{job_id}] ERROR: {e}", flush=True)


@app.get("/", response_class=HTMLResponse)
async def home():
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")


@app.post("/api/analyze")
async def start(
    video: UploadFile = File(...),
    api_key: str = Form(...),
    prompt: str = Form(...),
    count: int = Form(10),
    clip_length: float = Form(20)
):
    if not api_key.strip():
        raise HTTPException(400, "Нет API-ключа")

    if not prompt.strip():
        raise HTTPException(400, "Напиши, какие моменты искать")

    if not 1 <= count <= 30:
        raise HTTPException(400, "Количество: 1–30")

    if not 1 <= clip_length <= 180:
        raise HTTPException(400, "Длительность: 1–180 секунд")

    job_id = uuid.uuid4().hex[:12]
    work = Path(tempfile.mkdtemp(prefix="cliphunter_"))

    filename = Path(video.filename or "video.mp4").name
    source = work / filename

    size = 0

    try:
        with source.open("wb") as f:
            while True:
                data = await video.read(1024 * 1024)

                if not data:
                    break

                size += len(data)

                if size > MAX_VIDEO_SIZE:
                    raise HTTPException(
                        413,
                        "Видео слишком большое. Максимум 1 ГБ."
                    )

                f.write(data)

    finally:
        await video.close()

    if size == 0:
        raise HTTPException(400, "Файл пустой")

    jobs[job_id] = {
        "status": "running",
        "message": "Видео загружено. Запускаю обработку...",
        "percent": 1,
        "clips": [],
        "output": None
    }

    print(
        f"[{job_id}] START: {filename}, {size} bytes",
        flush=True
    )

    asyncio.create_task(
        process(
            job_id,
            source,
            work,
            api_key,
            prompt,
            count,
            clip_length
        )
    )

    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Задача не найдена")

    job = jobs[job_id]

    return {
        "status": job["status"],
        "message": job["message"],
        "percent": job.get("percent", 0),
        "clips": job.get("clips", []),
        "download": (
            f"/api/download/{job_id}"
            if job["status"] == "done" else None
        )
    }


@app.get("/api/download/{job_id}")
async def download(job_id: str):
    job = jobs.get(job_id)

    if not job or job["status"] != "done":
        raise HTTPException(404, "MP4 ещё не готов")

    return FileResponse(
        job["output"],
        media_type="video/mp4",
        filename="ClipHunter.mp4"
    )
