
import os
import re
import json
import uuid
import asyncio
import tempfile
import subprocess
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from google import genai
from google.genai import types

app = FastAPI()
jobs = {}
MODEL = "gemini-2.5-flash"
CHUNK = 360


def cmd(args):
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    return p.stdout.strip()


def duration(path):
    return float(cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ]))


def parse_json(text):
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("ИИ не вернул JSON")
    return json.loads(match.group())


def analyze_part(client, path, prompt, part_duration, count):
    uploaded = client.files.upload(
        file=str(path),
        config={"mime_type": "video/mp4"}
    )

    import time
    for _ in range(120):
        state = getattr(uploaded, "state", None)
        if "ACTIVE" in getattr(state, "name", str(state)).upper():
            break
        if "FAILED" in getattr(state, "name", str(state)).upper():
            raise RuntimeError("Gemini не обработал видео")
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)

    try:
        video = types.Part.from_uri(
            file_uri=uploaded.uri,
            mime_type=uploaded.mime_type or "video/mp4"
        )

        instruction = f"""
Ты анализируешь стрим для ClipHunter.

Изучи видео и аудио: события на экране, игровой контекст,
речь, слова, интонации, крики, смех, неожиданные звуки,
реакции и фейлы.

Запрос: {prompt}

Найди до {count} лучших моментов.
Не выдумывай события и реплики.
Таймкоды указывай в секундах от начала этого фрагмента.
В speech укажи услышанную речь или описание звука.

Длительность видео: {part_duration} секунд.

Верни только JSON:
{{
 "clips": [
  {{
   "start": 12.5,
   "end": 25.0,
   "reason": "Причина выбора",
   "speech": "Распознанная речь"
  }}
 ]
}}
"""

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
            raise RuntimeError("Пустой ответ Gemini")

        return parse_json(result.text)

    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


async def process(job_id, source, work, key, prompt, count, clip_length):
    try:
        client = genai.Client(api_key=key)

        total = await asyncio.to_thread(duration, source)

        if total < clip_length:
            raise ValueError("Видео короче заданной длительности")

        candidates = []
        offset = 0
        parts = []

        while offset < total:
            length = min(CHUNK, total - offset)
            path = work / f"part_{len(parts)}.mp4"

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
                str(path)
            ])

            actual = await asyncio.to_thread(duration, path)
            parts.append((path, offset, actual))
            offset += length

        for i, (path, start_offset, part_duration) in enumerate(parts):
            jobs[job_id]["message"] = (
                f"Анализ видео и звука: часть {i+1}/{len(parts)}"
            )
            jobs[job_id]["percent"] = 5 + int(55 * i / len(parts))

            data = await asyncio.to_thread(
                analyze_part,
                client,
                path,
                prompt,
                part_duration,
                count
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

        candidates.sort(key=lambda x: x["start"])

        unique = []
        for item in candidates:
            if all(
                abs(item["start"] - old["start"]) > clip_length * 0.6
                for old in unique
            ):
                unique.append(item)

        if not unique:
            raise ValueError("Подходящие моменты не найдены")

        if len(unique) > count:
            step = (len(unique) - 1) / max(1, count - 1)
            selected = [
                unique[round(i * step)]
                for i in range(count)
            ]
        else:
            selected = unique

        selected.sort(key=lambda x: x["start"])

        jobs[job_id]["message"] = "Создаю клипы..."
        jobs[job_id]["percent"] = 70

        clips = []

        for i, item in enumerate(selected):
            start = max(0, min(item["start"], total - clip_length))
            end = start + clip_length

            output = work / f"clip_{i}.mp4"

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
            item["end"] = round(end, 3)
            item["duration"] = clip_length

        jobs[job_id]["message"] = "Склеиваю MP4..."
        jobs[job_id]["percent"] = 90

        concat = work / "concat.txt"
        concat.write_text(
            "".join(f"file '{p.as_posix()}'\n" for p in clips)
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

        jobs[job_id].update({
            "status": "done",
            "message": "Готово!",
            "percent": 100,
            "clips": selected,
            "output": str(final)
        })

    except Exception as e:
        jobs[job_id].update({
            "status": "error",
            "message": str(e),
            "percent": 0
        })


@app.get("/", response_class=HTMLResponse)
async def home():
    return Path("index.html").read_text(encoding="utf-8")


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

    if not 1 <= count <= 30:
        raise HTTPException(400, "Количество: 1–30")

    if not 1 <= clip_length <= 180:
        raise HTTPException(400, "Длительность: 1–180 секунд")

    job_id = uuid.uuid4().hex[:12]
    work = Path(tempfile.mkdtemp())
    source = work / (video.filename or "video.mp4")

    with source.open("wb") as f:
        while True:
            data = await video.read(1024 * 1024)
            if not data:
                break
            f.write(data)

    jobs[job_id] = {
        "status": "running",
        "message": "Видео загружено",
        "percent": 1
    }

    asyncio.create_task(
        process(
            job_id, source, work,
            api_key, prompt, count, clip_length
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
