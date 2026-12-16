# /// script
# dependencies = ["rapidfuzz", "numpy", "pillow", "pillow-heif", "imagehash", "tqdm", "fastapi", "uvicorn", "httpx"]
# ///
"""uv run test_tgsearch.py — checks indexing/search/dedup logic (no Telegram, no OCR, no model)."""
import asyncio
import io
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import zlib
from contextlib import redirect_stdout
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import tgsearch
from tgsearch import VK, add, appearances, connect, dedup, embed, link, phash, same_picture, search, search_page

db = connect(":memory:")
add(db, -1001234567890, "Работа", 1, "2024-03-01 10:00", "Вася Пупкин", "глянь", "Пароль от WiFi: ёлка2024", "/a.jpg")
add(db, -1001234567890, "Работа", 2, "2024-06-01 10:00", "Петя", None, "Встреча в пятницу 18:00", "/b.jpg")
add(db, 42, "Мама", 3, "2025-01-01 10:00", "Мама", 'рецепт "борща"', "Свекла 2 шт", "/c.jpg")
add(db, 7, "Другой", 4, "2025-06-01 10:00", "Кто-то", None, "Пороль неверный", "/d.jpg")
add(db, 8, "Пусто", 5, "2025-07-01 10:00", "Кто-то", None, "", "/e.jpg")  # image without text
add(db, 8, "Пусто", 6, "2025-07-01 10:00", "Кто-то", None, "mid", "/f.jpg")  # text shorter than query
# picture 1 (/a.jpg) sent again, in another chat: a second appearance of the same image
add(db, 42, "Мама", 10, "2025-08-01 10:00", "Мама", "пересылаю", "Пароль от WiFi: ёлка2024", "/a.jpg", image=1)


def paths(**kw):
    return [r[3] for r in search(db, **kw)]


# exact (FTS trigram)
assert paths(text="ПАРОЛЬ от wifi") == ["/a.jpg"]  # case-insensitive, Cyrillic + Latin; one row per picture
assert paths(text="елка") == paths(text="ёлка") == ["/a.jpg"]  # ё == е
assert paths(text="борщ") == ["/c.jpg"]  # text also matches captions
assert paths(text='"борща"') == ["/c.jpg"]  # quotes in query don't break FTS syntax
assert paths(caption="глянь", sender="вася") == ["/a.jpg"]
assert paths(chat="работа") == ["/b.jpg", "/a.jpg"]  # newest first
assert paths(chat="работа", after="2024-04-01") == ["/b.jpg"]
assert paths(chat_ids=[42]) == ["/a.jpg", "/c.jpg"] and paths(chat_ids=[-1001234567890]) == ["/b.jpg", "/a.jpg"]  # exact id
assert paths(chat_ids=[42, 7]) == ["/a.jpg", "/d.jpg", "/c.jpg"]  # several chats
assert paths(before="2024-04-01") == ["/a.jpg"]  # no text filter at all
assert paths(text="пятниц", sender="вася") == []
assert paths(text="пороль от wifi") == []  # typo: exact misses
assert paths(text="пароль") == ["/a.jpg"]  # once, though sent twice
assert search(db, text="пароль")[0][1] == "Мама"  # shown via its newest appearance (2025-08)
assert paths(caption="пересылаю") == ["/a.jpg"]  # captions belong to appearances
assert paths(caption="борщ") == ["/c.jpg"] and paths(ocr="борщ") == []  # text = either, ocr/caption = just one
assert paths(ocr="свекла") == ["/c.jpg"] and paths(caption="свекла") == []
assert paths(ocr="свекла", caption="борщ") == ["/c.jpg"] and paths(ocr="свекла", caption="пароль") == []  # AND

# fuzzy
assert paths(text="пороль от wifi", min_score=80) == ["/a.jpg"]  # typo tolerated
assert paths(text="пароль", min_score=80, order="relevance") == ["/a.jpg", "/d.jpg"]  # exact beats newer typo
assert paths(text="пароль", min_score=80, chat="работа") == ["/a.jpg"]  # other filters still apply
assert paths(text="ёлка", min_score=80) == ["/a.jpg"]  # short query: no noise ("свекла" scores 75)
assert paths(text="зебра", min_score=80) == []
assert paths(text="solo mid", min_score=80) == []  # short/empty docs must not "contain" the query
assert paths(text="mid", min_score=80) == ["/f.jpg"]
assert len(paths(text="зебра", min_score=0)) == 6  # 0 = match everything (6 pictures, 7 appearances)
assert paths(ocr="борща", min_score=80) == [] and paths(ocr="свекла", min_score=80) == ["/c.jpg"]  # per field
assert paths(caption="рецепт борша", min_score=80) == ["/c.jpg"]  # message text is fuzzy too now
assert paths(ocr="свекло", caption="борщ", min_score=80) == ["/c.jpg"]  # both must pass
assert paths(ocr="свекло", caption="пароль", min_score=80) == []
edge = connect(":memory:")  # "either" = best of the two fields, not their concatenation (which lost this one)
add(edge, 1, "c", 1, "2025-01-01 10:00", "s", None, "завтра будет пого", "/x.jpg")
assert search(edge, text="погода", min_score=80) == search(edge, ocr="погода", min_score=80) != []
two = search(db, ocr="свекло", caption="борщ", min_score=80)[0][-1]
assert "\x1b[1mСвекл\x1b[0m" in two and "\x1b[1mборщ\x1b[0m" in two, two  # a highlight per query
assert "\x1b[1mПароль от WiFi\x1b[0m" in search(db, text="пороль от wifi", min_score=80)[0][-1]  # match highlighted

# accents on Latin letters don't matter, in the text or the query, exact or fuzzy; Cyrillic keeps its letters
pl = connect(":memory:")
add(pl, 1, "c", 1, "2025-01-01 10:00", "s", None, "Nie wiem, stąd idę. Łódź", "/pl.jpg")
add(pl, 1, "c", 2, "2025-01-02 10:00", "s", None, "Café à la carte", "/fr.jpg")
add(pl, 1, "c", 3, "2025-01-03 10:00", "s", None, "мой дом", "/ru.jpg")
add(pl, 1, "c", 4, "2025-01-04 10:00", "s", None, "x" * 50 + " zebra " + "y" * 50, "/long.jpg")
for kw in ({}, {"min_score": 80}):
    assert [r[3] for r in search(pl, text="STAD", **kw)] == ["/pl.jpg"]
    assert [r[3] for r in search(pl, text="cafe a la", **kw)] == [r[3] for r in search(pl, text="cafè", **kw)] == ["/fr.jpg"]
assert search(pl, text="мои дом") == []  # й is a letter of its own
assert [r[3] for r in search(pl, text="lodz", min_score=80)] == ["/pl.jpg"]  # ł: no accent to strip, fuzzy only
# the original letters marked; "…" only where the text goes on
assert search(pl, text="lodz", min_score=80)[0][-1] == "Nie wiem, stąd idę. \x1b[1mŁódź\x1b[0m (100%)"
assert search(pl, text="zebra", min_score=80)[0][-1] == f"…{'x' * 39} \x1b[1mzebra\x1b[0m {'y' * 39}… (100%)"

# message links, appearances
assert search(db, text="встреча")[0][4] == "https://t.me/c/1234567890/2"  # supergroup/channel
assert search(db, text="борщ", min_score=80)[0][4] == "tg://user?id=42"  # private chat: no message links, open chat
assert link(-555, 9) == "tg://openmessage?chat_id=555&message_id=9"  # basic group: best effort
assert appearances(db, [1, 2]) == {
    1: [("2024-03-01 10:00", "Работа", "Вася Пупкин", "https://t.me/c/1234567890/1", 1, 0),
        ("2025-08-01 10:00", "Мама", "Мама", "tg://user?id=42", 10, 0)],
    2: [("2024-06-01 10:00", "Работа", "Петя", "https://t.me/c/1234567890/2", 2, 0)]}
db.execute("INSERT INTO deleted VALUES (42, 10)")  # `repair` found msg 10 deleted in Telegram: still found, flagged
assert appearances(db, [1])[1][1][-1] == 1 and search(db, msg_id=10)[0][-2] == 1 and search(db, msg_id=1)[0][-2] == 0
db.execute("DELETE FROM deleted")

# message id lookup: picks that appearance (and shows the picture through it)
assert paths(msg_id=10) == ["/a.jpg"] and search(db, msg_id=10)[0][1] == "Мама"
assert search(db, text="пароль", msg_id=1)[0][1] == "Работа"
assert paths(msg_id=10, chat="работа") == []

# albums: msgs 1 and 2 were sent as one album (grouped_id 77), msg 3 alone
db.executemany("INSERT INTO albums VALUES (?,?,?)", [(-1001234567890, 1, 77), (-1001234567890, 2, 77), (42, 3, None)])
assert paths(album=(None, 2)) == ["/a.jpg", "/b.jpg"]  # in message order; /a shown via msg 1, its album appearance
assert paths(album=(-1001234567890, 1), order="new") == ["/a.jpg", "/b.jpg"]  # album order wins over sort
assert paths(album=(None, 3)) == [] and paths(album=(42, 1)) == []  # not an album / wrong chat
assert tgsearch.album_sizes(db, [(-1001234567890, 1), (42, 3), (42, 10)]) == {(-1001234567890, 1): 2}

# sort order: new (default) / old by message date, relevance = best match first
assert paths(chat="работа", order="old") == ["/a.jpg", "/b.jpg"]
early = dict(text="пароль", min_score=80, before="2025-07-01")  # /a only via its 2024-03 appearance here
assert paths(**early) == ["/d.jpg", "/a.jpg"]  # newest first, though /a matches better
assert paths(**early, order="old") == ["/a.jpg", "/d.jpg"]
assert paths(**early, order="relevance") == ["/a.jpg", "/d.jpg"]
assert search(db, text="пароль", min_score=80)[0][0] == "2025-08-01 10:00"  # sent twice: dated by newest appearance
assert search(db, text="пароль", min_score=80, order="old")[0][0] == "2024-03-01 10:00"


# text-only CLI and server: even an index with embeddings must not load a model, including through API calls
with tempfile.TemporaryDirectory() as d:
    from fastapi.testclient import TestClient

    root = Path(d)
    (root / "media/1").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(root / "media/1/1.jpg")
    index = root / "test.db"
    fixture = connect(index)
    add(fixture, 1, "sample", 1, "2025-01-01 10:00", "sample", "sample caption", "sample text", "media/1/1.jpg")
    fixture.execute("INSERT INTO emb VALUES (?, 1, ?)", (tgsearch.MODEL, np.array([1, 0, 0], np.float16).tobytes()))
    fixture.commit()
    fixture.close()
    with (patch.object(tgsearch, "HERE", root), patch.object(tgsearch, "connect", lambda: connect(index)),
          patch.object(tgsearch, "load_model", side_effect=AssertionError("loaded a model")),
          patch.object(tgsearch, "encode", side_effect=AssertionError("encoded a query")),
          patch.object(tgsearch, "tags", side_effect=AssertionError("generated tags"))):
        for args in (["search", "sample"], ["search", "sample", "--exact"], ["search", "--similar", "1"]):
            output = io.StringIO()
            with patch.object(sys, "argv", ["tgsearch.py", *args]), redirect_stdout(output):
                tgsearch.main()
            assert "#1 " in output.getvalue(), output.getvalue()
        # --copy: the first hit's file; no hits: the clipboard is left alone
        with (patch.object(tgsearch, "copy_image") as copy_image, redirect_stdout(io.StringIO()),
              patch.object(sys, "argv", ["tgsearch.py", "search", "sample", "--copy"])):
            tgsearch.main()
            assert copy_image.call_args.args == (root / "media/1/1.jpg",)
            copy_image.reset_mock()
            with patch.object(sys, "argv", ["tgsearch.py", "search", "no such text", "--copy"]):
                tgsearch.main()
            assert not copy_image.called
        with (patch("uvicorn.run") as run,
              patch.object(sys, "argv", ["tgsearch.py", "serve", "--no-model", "--port", "8123"]),
              patch.object(tgsearch.threading.Thread, "start", side_effect=AssertionError("started model warmup"))):
            tgsearch.main()
        assert run.call_args.kwargs == {"host": "127.0.0.1", "port": 8123}
        with TestClient(run.call_args.args[0]) as client:
            assert client.get("/api/models").json() == []
            assert client.get("/api/tags", params={"images": "1"}).json() == {}
            for params in ({"q": "sample"}, {"ocr": "sample", "exact": True}, {"caption": "caption"},
                           {"chat_id": "1", "source": "telegram", "order": "old"}):
                response = client.get("/api/search", params=params)
                assert response.status_code == 200, response.text
                assert response.json()["total"] == 1 and response.json()["hits"][0]["image_id"] == 1
            assert client.get("/api/search", params={"q": "sample", "page": 2, "limit": 1}).json() == {"total": 1, "hits": []}
            assert client.get("/api/chats").json()[0]["id"] == 1
            assert client.get("/media/1/1.jpg").status_code == 200
            for params in ({"meaning": "sample"}, {"similar": 1}, {"like": "0" * 16}):
                response = client.get("/api/search", params=params)
                assert response.status_code == 400 and "--no-model" in response.json()["detail"]
            response = client.post("/api/query-image", content=b"unused")
            assert response.status_code == 400 and "--no-model" in response.json()["detail"]
    # Default serve still warms up, advertises indexed models and serves tags.
    with (patch.object(tgsearch, "HERE", root), patch.object(tgsearch, "connect", lambda: connect(index)),
          patch("uvicorn.run") as run, patch.object(tgsearch, "tags", return_value={1: ["sample"]}) as model_tags):
        with patch.object(tgsearch.threading, "Thread") as warmup:
            tgsearch.serve(8000)
            warmup.return_value.start.assert_called_once()
        with TestClient(run.call_args.args[0]) as client:
            assert client.get("/api/models").json() == [{"name": tgsearch.MODEL, "count": 1}]
            assert client.get("/api/tags", params={"images": "1"}).json() == {"1": ["sample"]}
            model_tags.assert_called_once()
            assert client.get("/api/search", params={"similar": 1}).json()["total"] == 1
    assert "torch" not in sys.modules and "transformers" not in sys.modules

# copying a picture to the clipboard: any format goes as PNG (upright, alpha kept), a GIF as it is, animation
# included; a file that's gone, or a system without a clipboard tool, is a clear message (the platform call is
# faked: the real clipboard stays untouched)
with tempfile.TemporaryDirectory() as c:
    Image.new("RGBA", (8, 8), (1, 2, 3, 0)).save(f"{c}/a.png")
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (4, 2)).save(f"{c}/b.jpg", exif=exif)
    frames = []
    for i in (0, 1):  # two different frames: an animated GIF
        frame = Image.new("RGB", (8, 8), (255 * i, 0, 0))
        ImageDraw.Draw(frame).rectangle((4 * i, 0, 3 + 4 * i, 7), fill=(0, 255, 0))
        frames.append(frame)
    frames[0].save(f"{c}/c.gif", save_all=True, append_images=frames[1:])
    sent = []
    with (patch.object(tgsearch.sys, "platform", "linux"), patch.object(tgsearch.shutil, "which", return_value="/bin/wl-copy") as which,
          patch.object(tgsearch.subprocess, "run", side_effect=lambda cmd, **kw: sent.append((cmd, kw["input"])))):
        for name in ("a.png", "b.jpg", "c.gif"):
            tgsearch.copy_image(f"{c}/{name}")
        assert [cmd for cmd, _ in sent] == [["wl-copy", "--type", t] for t in ("image/png", "image/png", "image/gif")]
        a, b, gif = (Image.open(io.BytesIO(data)) for _, data in sent)
        assert a.mode == "RGBA" and a.getpixel((0, 0))[3] == 0  # alpha kept
        assert b.size == (2, 4)  # EXIF orientation applied: upright
        assert gif.n_frames == 2 and sent[2][1] == Path(f"{c}/c.gif").read_bytes()  # as it is
        which.side_effect = lambda tool: "/usr/bin/xclip" if tool == "xclip" else None  # X11: xclip, no wl-copy
        tgsearch.copy_image(f"{c}/a.png")
        assert sent[-1][0] == ["xclip", "-selection", "clipboard", "-t", "image/png"]
        try:
            tgsearch.copy_image(f"{c}/gone.jpg")
            assert False
        except SystemExit as e:
            assert "couldn't read" in str(e)
        which.side_effect, which.return_value = None, None  # no clipboard tool on this system
        try:
            tgsearch.copy_image(f"{c}/a.png")
            assert False
        except SystemExit as e:
            assert "wl-copy" in str(e)

# search by meaning (encoder faked: vectors are hand-made, so ranking is known)
def vec(*xs):
    v = np.array(xs, np.float32)
    return (v / np.linalg.norm(v)).astype(np.float16)


for image, v in {1: vec(1, 0, 0), 2: vec(0, 1, 0), 3: vec(.9, .1, 0)}.items():
    db.execute("INSERT INTO emb VALUES ('fake', ?, ?)", (image, v.tobytes()))
tgsearch.encode = lambda name, images=None, text=None: vec(1, 0, 0)[None]
assert paths(meaning="x", model="fake", order="relevance") == ["/a.jpg", "/c.jpg", "/b.jpg"]  # once per picture
assert paths(meaning="x", model="fake", before="2025-07-01") == ["/c.jpg", "/b.jpg", "/a.jpg"]  # newest first
assert paths(meaning="x", model="fake", limit=2, order="old") == ["/a.jpg", "/c.jpg"]  # 2 most similar, by date
assert paths(meaning="x", model="fake", chat="работа", order="relevance") == ["/a.jpg", "/b.jpg"]  # filters apply
assert paths(similar=2, model="fake", order="relevance")[0] == "/b.jpg"  # a picture is most like itself
assert paths(meaning="x", model="other") == []  # vectors are per model
assert search(db, meaning="x", model="fake", order="relevance")[0][-1] == "1.000 meaning similarity"
# pages: each a slice of one ranking + the total; for picture queries, each page = the next best, by date
assert [r[3] for r in search_page(db, chat="работа", limit=1, offset=1)[0]] == ["/a.jpg"]
assert search_page(db, chat="работа", limit=1, offset=1)[1] == 2
assert search_page(db, chat="работа", offset=5) == ([], 2)  # past the end
assert [r[3] for r in search_page(db, text="пароль", min_score=80, limit=1, offset=1)[0]] == ["/d.jpg"]  # fuzzy
assert [r[3] for r in search_page(db, meaning="x", model="fake", limit=1, offset=1, order="relevance")[0]] == ["/c.jpg"]
assert search_page(db, meaning="x", model="fake", limit=2)[1] == 3
# combined: text decides what matches (exact or fuzzy), the picture query ranks it
assert paths(text="встреча", meaning="x", model="fake") == ["/b.jpg"]
assert paths(text="пароль", min_score=80, meaning="x", model="fake", order="relevance") == ["/a.jpg"]  # /d: no vector
assert paths(chat="работа", similar=2, model="fake", order="relevance") == ["/b.jpg", "/a.jpg"]
hit = search(db, text="встреча", min_score=80, meaning="x", model="fake")[0][-1]
assert "\x1b[1mВстреча\x1b[0m" in hit and "(100%)" in hit and hit.endswith("0.000 meaning similarity"), hit
# meaning + similar: z-scored sum. /c (.9,.1) is near both (1,0,0) and (0,1,0)'s mix -> beats each extreme
both = search(db, meaning="x", similar=2, model="fake", order="relevance")
assert [r[3] for r in both][0] == "/c.jpg" and "similarity to #2" in both[0][-1], both

# look-alikes of a picture that isn't indexed (CLI file, web upload): its vector comes from the file
with tempfile.TemporaryDirectory() as d:
    here, tgsearch.HERE = tgsearch.HERE, Path(d)
    seen = []
    tgsearch.encode = lambda name, images=None, text=None: (
        seen.append(images[0].size) or vec(0, 1, 0)[None] if images else vec(1, 0, 0)[None])  # picture like #2's
    buf = io.BytesIO()
    Image.new("RGBA", (3000, 1000)).save(buf, "PNG")
    qid = tgsearch.save_query(buf.getvalue())
    assert tgsearch.save_query(buf.getvalue()) == qid  # same picture, same id: its search URL keeps working
    query = f"{d}/queries/{qid}.jpg"
    assert Image.open(query).size == (1024, 341)  # the model sees 256 px
    like = search(db, similar=query, model="fake", order="relevance")
    assert [r[3] for r in like] == ["/b.jpg", "/c.jpg", "/a.jpg"] and like[0][-1] == f"1.000 similarity to {qid}.jpg"
    assert paths(similar=query, model="fake", offset=1, limit=1, order="relevance") == ["/c.jpg"]
    assert seen == [(1024, 341)]  # encoded once, then cached (the web UI repeats a search per keystroke/page)
    assert paths(similar=query, meaning="x", model="fake", order="relevance")[0] == "/c.jpg"  # combines as #2 does
    try:
        tgsearch.save_query(b"not an image")
        raise AssertionError("saved a non-image")
    except ValueError:
        pass
    assert sorted(p.name for p in Path(d, "queries").iterdir()) == [f"{qid}.jpg"]
    tgsearch.HERE = here

with tempfile.TemporaryDirectory() as d:
    # embed: once per picture, only those missing vectors for that model; unreadable files skipped
    calls = []
    tgsearch.encode = lambda name, images=None, text=None: calls.append(len(images)) or np.ones((len(images), 3), np.float16)
    e = connect(":memory:")
    for i in range(3):
        Image.new("RGB", (8, 8)).save(f"{d}/{i}.jpg")
        add(e, 1, "c", i, "2024-01-01 00:00", "s", None, "", f"{d}/{i}.jpg")
    add(e, 2, "c2", 5, "2024-01-01 00:00", "s", None, "", f"{d}/0.jpg", image=1)  # same picture elsewhere
    add(e, 1, "c", 9, "2024-01-01 00:00", "s", None, "", f"{d}/missing.jpg")
    embed(e, "m1", batch=2)
    embed(e, "m1")  # nothing left to do
    embed(e, "m2")  # another model gets its own vectors
    assert calls == [2, 1, 3], calls
    assert dict(e.execute("SELECT model, count(*) FROM emb GROUP BY model")) == {"m1": 3, "m2": 3}

    # same_picture: recompressed/resized copy = same; same template with different text = different
    def meme(text, size=(400, 300)):
        img = Image.linear_gradient("L").resize(size).convert("RGB")
        draw = ImageDraw.Draw(img)
        draw.ellipse((120, 60, 280, 220), fill=(200, 80, 40))
        draw.text((20, 255), text, fill="black", font_size=28)
        return img

    meme("SOME CAPTION HERE").save(f"{d}/m.png")
    meme("SOME CAPTION HERE").resize((300, 225)).save(f"{d}/m_copy.jpg", quality=70)
    meme("OTHER WORDS THERE").save(f"{d}/m_other.png")
    assert (phash(f"{d}/m.png") ^ phash(f"{d}/m_copy.jpg")).bit_count() <= tgsearch.DUP_HASH_BITS
    # a PNG whose header claims 2.5G pixels: unreadable (no fingerprint), not a crash, nothing decoded
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    Path(f"{d}/bomb.png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 50000, 50000,
                                      8, 2, 0, 0, 0)) + chunk(b"IEND", b""))
    assert phash(f"{d}/bomb.png") is None
    tgsearch.open_image(f"{d}/m.png")  # registers HEIC support, which saving below needs too
    meme("SOME CAPTION HERE").save(f"{d}/m.heic")  # iPhone photo sent as a file: read in memory, kept as sent
    assert (phash(f"{d}/m.png") ^ phash(f"{d}/m.heic")).bit_count() <= tgsearch.DUP_HASH_BITS
    assert same_picture(f"{d}/m.png", f"{d}/m_copy.jpg", "", "")
    assert not same_picture(f"{d}/m.png", f"{d}/m_other.png", "SOME CAPTION HERE", "OTHER WORDS THERE")
    assert not same_picture(f"{d}/m.png", f"{d}/nope.png", "", "")  # unreadable: never merge
    # identical pixels but clearly different text (caption changed in a tiny area): OCR vetoes
    assert not same_picture(f"{d}/m.png", f"{d}/m_copy.jpg", "THE PRESIDENT Sequence of Events YOU enter the room",
                            "THE PRESIDENT Sequence of Events УТРОМ ПРЕСС КАЧАТ ТУРНИК")
    assert same_picture(f"{d}/m.png", f"{d}/m_copy.jpg", "THEN ДЕН", "ДЕН")  # OCR noise is not a veto

    # dedup: copies merge into the biggest file, every appearance kept, other picture untouched
    tgsearch.trash = lambda p: Path(p).unlink()  # not the real Trash in tests
    x = connect(":memory:")
    add(x, 1, "A", 1, "2024-01-01 00:00", "s", "first", "SOME CAPTION HERE", f"{d}/m_copy.jpg")
    add(x, 2, "B", 7, "2024-02-01 00:00", "s", "second", "S0ME CAPTlON HERE", f"{d}/m.png")
    add(x, 3, "C", 9, "2024-03-01 00:00", "s", None, "OTHER WORDS THERE", f"{d}/m_other.png")
    x.execute("INSERT INTO emb VALUES ('m', 1, x'00'), ('m', 2, x'00')")
    dedup(x)
    assert x.execute("SELECT id, path FROM images ORDER BY id").fetchall() == [(2, f"{d}/m.png"), (3, f"{d}/m_other.png")]
    assert sorted(x.execute("SELECT msg_id, image, images.path, ocr FROM media JOIN images ON images.id = image")) == [  # each keeps its own OCR text
        (1, 2, f"{d}/m.png", "SOME CAPTION HERE"), (7, 2, f"{d}/m.png", "S0ME CAPTlON HERE"),
        (9, 3, f"{d}/m_other.png", "OTHER WORDS THERE")]
    assert x.execute("SELECT image FROM emb").fetchall() == [(2,)]
    assert not Path(f"{d}/m_copy.jpg").exists() and Path(f"{d}/m.png").exists()
    assert [r[1] for r in search(x, caption="first")] == ["A"]  # appearance's own caption still searchable

    # tags: labels closest to a picture, minus half their library-wide closeness ("meme" fits everything)
    (Path(d) / "tags.txt").write_text("# comment\nmeme\ncat\ndog\n")
    tgsearch.HERE = Path(d)
    lab = {"meme": vec(1, 1, 1), "cat": vec(1, 0, 0), "dog": vec(0, 1, 0)}
    tgsearch.encode = lambda name, images=None, text=None: np.stack([lab[t] for t in text])
    g = connect(":memory:")
    for image, v in {1: vec(1, .1, .3), 2: vec(.1, 1, .3), 3: vec(.3, .3, 1)}.items():
        g.execute("INSERT INTO emb VALUES ('m', ?, ?)", (image, v.tobytes()))
    assert tgsearch.tags(g, [1, 2, 3], "m", k=2) == {1: ["cat", "meme"], 2: ["dog", "meme"], 3: ["meme", "cat"]}
    assert tgsearch.tags(g, [1], "nope") == {}  # model without vectors: no tags, no crash

    # migration 0 -> 1: source + url stored per appearance (VK's url from `links`, Telegram's computed), media.path
    # dropped, picture paths relative to the folder (unless outside it); lossless, backed up, version set
    old = sqlite3.connect(f"{d}/old.db")
    old.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, path TEXT, phash TEXT, photo_id INTEGER UNIQUE)")
    old.execute("""CREATE VIRTUAL TABLE media USING fts5(ocr, caption, sender, chat, chat_id UNINDEXED,
        msg_id UNINDEXED, date UNINDEXED, path UNINDEXED, image UNINDEXED, tokenize='trigram')""")
    old.execute("CREATE TABLE links (chat_id INTEGER, msg_id INTEGER, url TEXT, PRIMARY KEY (chat_id, msg_id)) WITHOUT ROWID")
    old.executemany("INSERT INTO images (path) VALUES (?)", [(f"{d}/media/42/7.jpg",), ("/elsewhere/x.jpg",)])
    old.execute(f"INSERT INTO media VALUES ('текст', 'подпись', 'Вася', 'Мама', 42, 7, '2024-01-01 00:00', '{d}/media/42/7.jpg', 1)")
    old.execute(f"INSERT INTO media VALUES ('текст', '', '', 'VK: liked photos', {VK}, 1, '2024-01-02 00:00', '{d}/media/42/7.jpg', 1)")
    old.execute("INSERT INTO media VALUES ('', '', 'Петя', 'Чат', -1001234567890, 9, '2024-01-03 00:00', '/elsewhere/x.jpg', 2)")
    old.execute(f"INSERT INTO links VALUES ({VK}, 1, 'https://vk.ru/photo-5_7')")
    old.commit()
    old.close()
    new = connect(f"{d}/old.db")
    assert new.execute("PRAGMA user_version").fetchone() == (tgsearch.VERSION,) and Path(f"{d}/old.db.bak-v0").exists()
    assert new.execute("SELECT path FROM images").fetchall() == [("media/42/7.jpg",), ("/elsewhere/x.jpg",)]
    assert new.execute("SELECT source, chat_id, msg_id, url, image FROM media").fetchall() == [
        ("telegram", 42, 7, "tg://user?id=42", 1), ("vk", VK, 1, "https://vk.ru/photo-5_7", 1),
        ("telegram", -1001234567890, 9, "https://t.me/c/1234567890/9", 2)]
    assert not new.execute("SELECT 1 FROM sqlite_master WHERE name IN ('links', 'media_v0')").fetchall()
    assert [r[3] for r in search(new, text="текст")] == ["media/42/7.jpg"] and search(new, sources=["vk"])[0][4].startswith("https://vk")
    new.close()
    assert connect(f"{d}/old.db").execute("SELECT count(*) FROM media").fetchone() == (3,)  # opened again: no rerun

    # migration 1 -> 2: the index is rebuilt to ignore accents
    old = sqlite3.connect(f"{d}/v1.db")
    old.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, path TEXT, phash TEXT, photo_id INTEGER UNIQUE)")
    old.execute(tgsearch.MEDIA.replace(" remove_diacritics 1", ""))
    old.execute("INSERT INTO images (path) VALUES ('media/1/1.jpg')")
    old.execute("INSERT INTO media VALUES ('stąd', '', 'Вася', 'Чат', 'telegram', 1, 1, '2024-01-01 00:00', 'tg://user?id=1', 1)")
    old.execute("PRAGMA user_version = 1")
    old.commit()
    assert not old.execute("SELECT 1 FROM media WHERE media MATCH 'stad'").fetchall()
    old.close()
    new = connect(f"{d}/v1.db")
    assert new.execute("PRAGMA user_version").fetchone() == (tgsearch.VERSION,) and Path(f"{d}/v1.db.bak-v1").exists()
    assert [r[3] for r in search(new, text="stad", sender="вася")] == ["media/1/1.jpg"]
    assert not new.execute("SELECT 1 FROM sqlite_master WHERE name = 'media_v1'").fetchall()
    new.close()
    try:  # pre-dedup layout: refused, not mangled
        pre = sqlite3.connect(f"{d}/pre.db")
        pre.execute("CREATE VIRTUAL TABLE media USING fts5(ocr, chat_id UNINDEXED, path UNINDEXED)")
        pre.commit()
        connect(f"{d}/pre.db")
        assert False
    except SystemExit:
        pass

# sync: photos and images sent as files come as two streams, merged back into message order (= resume order)
async def msgs(*ids):
    for i in ids:
        yield SimpleNamespace(id=i)


async def merged(a, b):
    return [m.id async for m in tgsearch.merge(msgs(*a), msgs(*b))]
assert asyncio.run(merged([1, 4, 5], [2, 3, 6, 7])) == [1, 2, 3, 4, 5, 6, 7]
assert asyncio.run(merged([], [2])) == [2] and asyncio.run(merged([1], [])) == [1] and asyncio.run(merged([], [])) == []

# repair, against a fake Telegram: msg 3 deleted there, msg 4's caption edited, the picture of msgs 1 and 2 lost
# its file (saved from msg 2: downloaded from there, not from the copy in msg 1), msg 6's path is outside the folder
with tempfile.TemporaryDirectory() as d:
    tgsearch.HERE = Path(d)
    tgsearch.embed = lambda db: None  # tested above
    (Path(d) / "media/5").mkdir(parents=True)
    for mid in (3, 4):
        Image.new("RGB", (8, 8)).save(f"{d}/media/5/{mid}.jpg")
    r = connect(":memory:")
    add(r, 5, "Old name", 1, "2024-01-01 00:00", "s", "", "", f"{d}/media/5/2.jpg")
    add(r, 5, "Old name", 2, "2024-01-02 00:00", "s", "", "", f"{d}/media/5/2.jpg", image=1)
    add(r, 5, "Old name", 3, "2024-01-03 00:00", "s", "", "", f"{d}/media/5/3.jpg")
    add(r, 5, "Old name", 4, "2024-01-04 00:00", "s", "old", "", f"{d}/media/5/4.jpg")
    add(r, 5, "Old name", 6, "2024-01-06 00:00", "s", "", "", "/elsewhere/media/5/6.jpg")
    alive = {i: SimpleNamespace(id=i, message="new ё" if i == 4 else "") for i in (1, 2, 4, 6)}
    fetched, asked = [], []

    class FakeTelegram:
        def get_messages(self, chat, ids):
            asked.extend(ids)
            return [alive.get(i) for i in ids]

        def download_media(self, m, file):
            fetched.append(m.id)
            Image.new("RGB", (8, 8)).save(file, "JPEG")
            return file
    tgsearch.repair(FakeTelegram(), r, [SimpleNamespace(id=5, name="Новое имя")])
    assert r.execute("SELECT * FROM deleted").fetchall() == [(5, 3)] and search(r, msg_id=3)[0][-2] == 1
    assert r.execute("SELECT caption FROM media WHERE msg_id = 4").fetchone() == ("new е",)
    assert fetched == [2] and Path(f"{d}/media/5/2.jpg").exists() and not Path("/elsewhere").exists()
    assert {c for (c,) in r.execute("SELECT chat FROM media")} == {"Новое имя"}
    tgsearch.repair(FakeTelegram(), r, [SimpleNamespace(id=5, name="Новое имя")])  # again: nothing to do
    assert fetched == [2] and r.execute("SELECT count(*) FROM deleted").fetchone() == (1,)
    Path(f"{d}/media/5/2.jpg").unlink()  # --missing: asks only for the messages of the missing picture
    asked.clear()
    tgsearch.repair(FakeTelegram(), r, [SimpleNamespace(id=5, name="Новое имя")], missing_only=True)
    assert asked == [1, 2] and fetched == [2, 2] and Path(f"{d}/media/5/2.jpg").exists()

# unindex chat 5. Its pictures: A only there; B also in chats 6 and 7 (its file moves to chat 6's folder, named after its
# oldest appearance left, a leftover file holding that name); C also in chat 6, saved from there (stays put); D only
# there but stored in another folder; E only there, stored outside the folder (untouched); F also in chat 6, file missing
with tempfile.TemporaryDirectory() as d:
    here = tgsearch.HERE = Path(d, "here")
    m = here / "media"
    for path, data in {m / "5/1.jpg": b"A", m / "5/2.jpg": b"B", m / "6/3.jpg": b"C", m / "6/9.jpg": b"leftover",
                       m / "8/x.jpg": b"D", Path(d, "out/e.jpg"): b"E"}.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    binned = {}

    def fake_trash(p):  # what went to the Trash: a folder (its files) or a file (None)
        p = Path(p)
        binned[p.relative_to(m).as_posix()] = sorted(f.name for f in p.iterdir()) if p.is_dir() else None
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    tgsearch.trash = fake_trash
    u = connect(":memory:")
    add(u, 5, "Уходит", 1, "2024-01-01 00:00", "s", "", "alpha", m / "5/1.jpg")  # A = image 1
    add(u, 5, "Уходит", 2, "2024-01-02 00:00", "s", "", "bravo", m / "5/2.jpg")  # B = 2
    add(u, 7, "Другой", 4, "2024-03-01 00:00", "s", "", "bravo", None, image=2)
    add(u, 6, "Ёлки", 9, "2024-02-01 00:00", "s", "", "bravo", None, image=2)  # B's oldest appearance left
    add(u, 6, "Ёлки", 3, "2024-01-03 00:00", "s", "", "charlie", m / "6/3.jpg")  # C = 3
    add(u, 5, "Уходит", 3, "2024-01-04 00:00", "s", "", "charlie", None, image=3)
    add(u, 5, "Уходит", 4, "2024-01-05 00:00", "s", "", "delta", m / "8/x.jpg")  # D = 4
    add(u, 5, "Уходит", 5, "2024-01-06 00:00", "s", "", "echo", Path(d, "out/e.jpg"))  # E = 5
    add(u, 5, "Уходит", 6, "2024-01-07 00:00", "s", "", "foxtrot", m / "5/6.jpg")  # F = 6
    add(u, 6, "Ёлки", 10, "2024-01-08 00:00", "s", "", "foxtrot", None, image=6)
    add(u, 6, "Ёлки 2", 11, "2024-05-01 00:00", "s", "", "charlie", None, image=3)  # chat 6, renamed since
    u.executemany("INSERT INTO emb VALUES (?, ?, x'00')", [(mo, i) for mo in ("m", "m2") for i in range(1, 7)])
    u.executemany("INSERT INTO albums VALUES (?, ?, NULL)", [(5, 1), (5, 2), (6, 9)])
    u.executemany("INSERT INTO deleted VALUES (?, ?)", [(5, 3), (6, 3)])
    u.executemany("INSERT INTO files_scanned VALUES (?)", [(5,), (6,)])
    u.commit()
    # chats by id or exact name (any it had; ё == е), with the latest name
    assert tgsearch.indexed_chats(u, ["Ёлки", "7", "ёлки", "8"]) == {6: "Елки 2", 7: "Другой"}
    tgsearch.input = lambda prompt: "n"
    assert not tgsearch.confirm_unindex(u, {5: "Уходит"})
    tgsearch.input = lambda prompt: "y"
    assert tgsearch.confirm_unindex(u, {5: "Уходит"})
    del tgsearch.input
    assert tgsearch.unindex(u, [5]) == (3, 3, 2)  # A, D, E gone; B, C, F kept; A's and D's bytes trashed
    assert {c for (c,) in u.execute("SELECT chat_id FROM media")} == {6, 7}
    assert u.execute("SELECT id, path FROM images ORDER BY id").fetchall() == [
        (2, "media/6/9-2.jpg"), (3, "media/6/3.jpg"), (6, "media/6/10.jpg")]  # F's: `repair` downloads it there
    assert (m / "6/9-2.jpg").read_bytes() == b"B" and (m / "6/9.jpg").read_bytes() == b"leftover"
    assert not (m / "5").exists() and not (m / "6/10.jpg").exists() and Path(d, "out/e.jpg").exists()
    assert binned == {"5": ["1.jpg"], "8/x.jpg": None}  # B's old name was not in the Trash: no copy of a kept picture
    assert u.execute("SELECT DISTINCT image FROM emb ORDER BY 1").fetchall() == [(2,), (3,), (6,)]
    assert [u.execute(f"SELECT chat_id FROM {t}").fetchall() for t in ("albums", "deleted", "files_scanned")] == [[(6,)]] * 3
    assert [r[3] for r in search(u, chat_ids=[6], order="old")] == ["media/6/3.jpg", "media/6/10.jpg", "media/6/9-2.jpg"]
    assert search(u, text="alpha") == [] and len(search(u, text="bravo")) == 1
    assert tgsearch.unindex(u, [5]) == (0, 0, 0)  # again: nothing left

# the chat picker's ctrl-x marks (fzf runs pick.sh): indexed chats only, toggled; the header lists them; with some
# marked and nothing TAB-selected, ENTER doesn't return (= sync) the chat under the cursor
with tempfile.TemporaryDirectory() as d:
    Path(d, "pick.sh").write_text(tgsearch.PICK_SH)
    marks = Path(d, "marks")
    marks.touch()
    sh = lambda *a, n=0: subprocess.run(["sh", f"{d}/pick.sh", marks, *a], capture_output=True, text=True, check=True,
                                        env={**os.environ, "FZF_SELECT_COUNT": str(n)}).stdout
    a, b = "Работа 'x' $(oops)\t-100123\t✓ 5 indexed", "Мама\t42\t✓ 1 indexed"
    for line in (a, b, "Новый\t7"):
        sh("toggle", line)
    assert marks.read_text().splitlines() == [a, b]
    assert sh("header", "keys") == "keys\nun-index: Работа 'x' $(oops), Мама"
    assert sh("enter") == "become(true)\n" and sh("enter", n=1) == "accept\n"
    sh("toggle", a)
    sh("toggle", b)
    assert marks.read_text() == "" and sh("header", "keys") == "keys" and sh("enter") == "accept\n"

# vk: an archive's saved photos (image links; one expired) and likes (bare links: each photo's page is read), against
# a fake VK. Pictures a/b/c; the liked -5_7 is picture a again, -5_8's page shows nothing.
with tempfile.TemporaryDirectory() as d:
    tgsearch.HERE = Path(d)
    tgsearch.analyze = lambda p: ("", phash(p))  # no OCR here
    jpeg = {}
    for i, name in enumerate("abc"):
        buf = io.BytesIO()
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (64, 64, 3), np.uint8)).save(buf, "JPEG")
        jpeg[f"https://img/{name}.jpg"] = buf.getvalue()
    jpeg["https://img/a.jpg?x=1&y=2"] = jpeg.pop("https://img/a.jpg")
    viewer = lambda p, url, ts, author: "<script>ajax.preload('al_photos.php', {}, [" + json.dumps({
        "accessKey": "k", "id": p, "date": f'<span data-date="{ts}">…</span>', "author": author, "desc": "",
        "x_": ["https://img/small.jpg", 2, 2], "z_": [url, 64, 64]}, separators=(",", ":")) + "])</script>"  # VK's: no spaces
    pages = {"https://vk.ru/photo1_3": "r.apiPrefetchCache = " + json.dumps([{"method": "photos.getById", "response": [
                 {"date": 1, "text": "", "sizes": [{"width": 64, "height": 64, "url": "https://img/c.jpg"}]}]}]) + ";",
             "https://vk.ru/photo-5_6": viewer("-5_6", "https://img/b.jpg", 1500000000, "Группа"),
             "https://vk.ru/photo-5_7": viewer("-5_7", "https://img/a.jpg?x=1&y=2", 1600000000, "<a>Мемы &amp; co</a>"),
             "https://vk.ru/photo-5_8": viewer("-5_8", "/images/x_null.gif", 1, "").replace(  # a gone photo
                 "https://img/small.jpg", "/images/x_null.gif")}

    fetched = []

    def fake_get(opener, url):
        fetched.append(url)
        if url == "https://img/expired.jpg":
            raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)
        h = Message()
        h["Content-Type"] = "text/html; charset=utf-8" if url in pages else "image/jpeg"
        return (pages[url].encode() if url in pages else jpeg[url]), h
    tgsearch.vk_get = fake_get
    item = lambda p, img="", desc="", place="", date="": (
        f"""<div class="item"><div class='item__main'><a href="https://vk.ru/photo{p}">{img and f'<img src="{img}">'}"""
        f"""</a></div><div class='item__main'>{desc}</div><div class='item__main'><a href="https://vk.ru/photo{p}">"""
        f"""vk.ru/photo{p}</a></div><div class='item__tertiary'>{place}</div><div class='item__tertiary'>"""
        f"""<div class="clear_fix">{date} </div></div></div>""")
    archive = {  # newest first, like VK's; likes10 is older than likes2
        "photos/photo-albums/-15.html": '<div class="ui_crumb" >Фотографии</div><div class="ui_crumb" >Сохранённые фото</div>'
            + item("1_3", "https://img/expired.jpg", date="1 дек 2023 в 10:00")
            + item("1_2", "https://img/a.jpg?x=1&amp;y=2", "Лето<br>на даче &#128526;", "Москва", "3 июл 2020 в 9:03"),
        "likes/photo/likes2.html": item("-5_7"), "likes/photo/likes10.html": item("-5_8") + item("-5_6")}
    for name, page in archive.items():
        (Path(d) / "vk" / name).parent.mkdir(parents=True, exist_ok=True)
        (Path(d) / "vk" / name).write_bytes(page.encode("cp1251", "xmlcharrefreplace"))
    v = connect(":memory:")
    local = lambda ts: time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
    for _ in range(2):  # the rerun adds nothing
        tgsearch.vk_import(v, f"{d}/vk")
        assert v.execute("SELECT chat_id, msg_id, chat, date, sender, caption, image FROM media ORDER BY 1, 2").fetchall() == [
            (VK - 15, 1, "VK: Сохраненные фото", "2020-07-03 09:03", "", "Лето\nна даче 😎\nМосква", 1),
            (VK - 15, 2, "VK: Сохраненные фото", "2023-12-01 10:00", "", "", 2),  # link expired: image via its page
            (VK, 1, "VK: liked photos", local(1500000000), "Группа", "", 3),  # msg ids: like order (no like dates)
            (VK, 2, "VK: liked photos", local(1600000000), "Мемы & co", "", 1)]  # a copy of the saved picture a
    assert not Path(f"{d}/media/{VK}/-5_7.jpg").exists() and Path(f"{d}/media/{VK - 15}/1_2.jpg").exists()
    assert [r[4] for r in search(v, chat_ids=[VK])] == ["https://vk.ru/photo-5_7", "https://vk.ru/photo-5_6"]
    assert v.execute("SELECT DISTINCT source FROM media").fetchall() == [("vk",)]
    add(v, 42, "Мама", 1, "2024-01-01 00:00", "Мама", None, "", f"{d}/media/{VK - 15}/1_2.jpg", image=1)  # in Telegram too
    assert [r[7] for r in search(v, sources=["telegram"])] == [42] and len(search(v, sources=["vk"])) == 3
    assert len(search(v, sources=["telegram", "vk"])) == len(search(v)) == 3  # one row per picture
    v.execute("DELETE FROM media WHERE chat_id = 42")
    assert fetched.count("https://vk.ru/photo-5_8") == 1  # showed nothing: remembered, the rerun didn't ask again
    pages["https://vk.ru/photo-5_8"] = viewer("-5_8", "https://img/c.jpg", 1, "")  # visible now (e.g. joined the group)
    tgsearch.vk_import(v, f"{d}/vk", retry=True)
    assert v.execute("SELECT count(*) FROM vk_hidden").fetchone() == (0,) and len(search(v, chat_ids=[VK])) == 3
print("ok")
