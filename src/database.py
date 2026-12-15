"""Persistent SQLite storage for SalesAgent AI.

Stores:
- Product-isolated Knowledge Base documents & chunk embeddings
- Persistent background video render jobs (queued -> processing -> completed/failed)
- Leads & Prospects CRM records
- Live Q&A interaction logs & real platform activity feed
- Workspace settings
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from src.config import DB_PATH, DEFAULT_TTS_VOICE, MAX_UPLOAD_SIZE_MB, OUTPUTS_DIR, PRODUCT_PROFILES


DEFAULT_SETTINGS: dict[str, str] = {
    "workspace_name": "SalesAgent AI Workspace",
    "company_brand": "SalesAgent AI",
    "default_voice": DEFAULT_TTS_VOICE,
    "default_presentation_style": "ai_presenter",
    "default_num_scenes": "3",
    "include_intro_outro": "true",
    "include_captions": "true",
    "max_upload_mb": str(MAX_UPLOAD_SIZE_MB),
}


@contextmanager
def get_conn(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a WAL-mode SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database schema and default settings idempotently."""
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                version TEXT NOT NULL DEFAULT '1.0',
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Indexed',
                error_message TEXT,
                uploaded_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                UNIQUE(product_id, filename)
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                product_id TEXT NOT NULL,
                document_id INTEGER NOT NULL,
                document_name TEXT NOT NULL,
                section TEXT NOT NULL,
                page_number INTEGER,
                version TEXT NOT NULL DEFAULT '1.0',
                text TEXT NOT NULL,
                embedding_json TEXT,
                FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS render_jobs (
                job_id TEXT PRIMARY KEY,
                product_id TEXT NOT NULL,
                title TEXT NOT NULL,
                persona TEXT,
                industry TEXT,
                company_name TEXT,
                presentation_style TEXT NOT NULL DEFAULT 'ai_presenter',
                voice TEXT NOT NULL,
                status TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0.0,
                stage_message TEXT,
                filename TEXT,
                size_kb REAL,
                duration_sec REAL,
                script_json TEXT,
                error_stage TEXT,
                error_message TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                completed_at REAL
            );

            CREATE TABLE IF NOT EXISTS leads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                company TEXT NOT NULL,
                email TEXT DEFAULT '',
                designation TEXT DEFAULT '',
                product_id TEXT NOT NULL,
                interest_level TEXT NOT NULL DEFAULT 'Medium',
                interest_is_ai_estimated INTEGER NOT NULL DEFAULT 1,
                follow_up_status TEXT NOT NULL DEFAULT 'New Lead',
                ai_insight TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                created_at REAL NOT NULL,
                last_interaction_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS qa_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id TEXT NOT NULL,
                lead_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                detected_intent TEXT NOT NULL DEFAULT 'General',
                grounded INTEGER NOT NULL DEFAULT 1,
                sources_json TEXT NOT NULL DEFAULT '[]',
                response_time_ms INTEGER NOT NULL DEFAULT 0,
                video_filename TEXT,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                product_id TEXT,
                summary TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS workspace_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS products (
                product_key TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                industry TEXT NOT NULL,
                tagline TEXT NOT NULL DEFAULT '',
                default_topic TEXT NOT NULL DEFAULT '',
                personas_json TEXT NOT NULL DEFAULT '[]',
                sample_questions_json TEXT NOT NULL DEFAULT '[]',
                is_builtin INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_docs_product ON documents(product_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_product ON chunks(product_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
            CREATE INDEX IF NOT EXISTS idx_jobs_product ON render_jobs(product_id);
            CREATE INDEX IF NOT EXISTS idx_jobs_created ON render_jobs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_qa_product ON qa_logs(product_id);
            CREATE INDEX IF NOT EXISTS idx_leads_product ON leads(product_id);
            """
        )
        for k, v in DEFAULT_SETTINGS.items():
            conn.execute(
                "INSERT OR IGNORE INTO workspace_settings(key, value) VALUES (?, ?)",
                (k, v),
            )
        now = time.time()
        for prof in PRODUCT_PROFILES.values():
            conn.execute(
                """
                INSERT OR IGNORE INTO products(
                    product_key, name, industry, tagline, default_topic,
                    personas_json, sample_questions_json, is_builtin, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    prof.key,
                    prof.name,
                    prof.industry,
                    prof.tagline,
                    prof.default_topic,
                    json.dumps(prof.personas),
                    json.dumps(prof.sample_questions),
                    now,
                ),
            )


# ---------------------------------------------------------------------------
# Document & Chunk Persistence
# ---------------------------------------------------------------------------
def get_document_by_name(product_id: str, filename: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE product_id = ? AND filename = ?",
            (product_id, filename),
        ).fetchone()
        return dict(row) if row else None


def get_document_by_hash(product_id: str, sha256: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE product_id = ? AND sha256 = ?",
            (product_id, sha256),
        ).fetchone()
        return dict(row) if row else None


def get_document(doc_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None


def upsert_document(
    product_id: str,
    filename: str,
    file_type: str,
    size_bytes: int,
    sha256: str,
    version: str,
    chunk_count: int,
    status: str = "Indexed",
    error_message: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    now = time.time()
    with get_conn(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM documents WHERE product_id = ? AND filename = ?",
            (product_id, filename),
        ).fetchone()
        if existing:
            doc_id = int(existing["id"])
            conn.execute(
                """
                UPDATE documents
                SET file_type = ?, size_bytes = ?, sha256 = ?, version = ?,
                    chunk_count = ?, status = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (file_type, size_bytes, sha256, version, chunk_count, status, error_message, now, doc_id),
            )
            return doc_id
        cur = conn.execute(
            """
            INSERT INTO documents(product_id, filename, file_type, size_bytes, sha256, version, chunk_count, status, error_message, uploaded_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (product_id, filename, file_type, size_bytes, sha256, version, chunk_count, status, error_message, now, now),
        )
        return int(cur.lastrowid)


def replace_document_chunks(
    document_id: int,
    chunk_rows: list[dict[str, Any]],
    db_path: Path = DB_PATH,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        for row in chunk_rows:
            conn.execute(
                """
                INSERT INTO chunks(chunk_id, product_id, document_id, document_name, section, page_number, version, text, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["chunk_id"],
                    row["product_id"],
                    document_id,
                    row["document_name"],
                    row["section"],
                    row.get("page_number"),
                    row.get("version", "1.0"),
                    row["text"],
                    json.dumps(row["embedding"]) if row.get("embedding") is not None else None,
                ),
            )
        conn.execute(
            "UPDATE documents SET chunk_count = ?, updated_at = ? WHERE id = ?",
            (len(chunk_rows), time.time(), document_id),
        )


def list_documents(product_id: str | None = None, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        if product_id and product_id != "all":
            rows = conn.execute(
                "SELECT * FROM documents WHERE product_id = ? ORDER BY updated_at DESC, filename ASC",
                (product_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC, filename ASC"
            ).fetchall()
        return [dict(r) for r in rows]


def delete_document(doc_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            return None
        doc = dict(row)
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return doc


def load_product_chunks(product_id: str, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT chunk_id, product_id, document_id, document_name, section, page_number, version, text, embedding_json
            FROM chunks
            WHERE product_id = ?
            ORDER BY document_id ASC, chunk_id ASC
            """,
            (product_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_document_chunks(doc_id: int, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT chunk_id, section, page_number, version, text FROM chunks WHERE document_id = ? ORDER BY chunk_id ASC",
            (doc_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Persistent Video Render Jobs
# ---------------------------------------------------------------------------
def create_render_job(
    job_id: str,
    product_id: str,
    title: str,
    persona: str,
    industry: str,
    company_name: str,
    presentation_style: str,
    voice: str,
    filename: str,
    script_payload: dict[str, Any],
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    now = time.time()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO render_jobs(
                job_id, product_id, title, persona, industry, company_name,
                presentation_style, voice, status, progress, stage_message,
                filename, script_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0.0, 'Queued for processing', ?, ?, ?, ?)
            """,
            (
                job_id,
                product_id,
                title,
                persona,
                industry,
                company_name,
                presentation_style,
                voice,
                filename,
                json.dumps(script_payload),
                now,
                now,
            ),
        )
    return get_render_job(job_id, db_path) or {}


def update_render_job(job_id: str, db_path: Path = DB_PATH, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = time.time()
    cols = ", ".join(f"{k} = ?" for k in fields.keys())
    vals = list(fields.values()) + [job_id]
    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE render_jobs SET {cols} WHERE job_id = ?", vals)


def get_render_job(job_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM render_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        if d.get("filename") and d.get("status") == "completed":
            d["video_url"] = f"/outputs/{d['filename']}"
            d["download_url"] = f"/api/videos/{d['filename']}/download"
        else:
            d["video_url"] = None
            d["download_url"] = None
        return d


def list_render_jobs(limit: int = 30, product_id: str | None = None, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        if product_id and product_id != "all":
            rows = conn.execute(
                "SELECT * FROM render_jobs WHERE product_id = ? ORDER BY created_at DESC LIMIT ?",
                (product_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM render_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if d.get("filename") and d.get("status") == "completed":
                d["video_url"] = f"/outputs/{d['filename']}"
                d["download_url"] = f"/api/videos/{d['filename']}/download"
            result.append(d)
        return result


def delete_render_job_by_filename(filename: str, db_path: Path = DB_PATH) -> None:
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM render_jobs WHERE filename = ?", (filename,))


# ---------------------------------------------------------------------------
# Leads & Prospects CRM
# ---------------------------------------------------------------------------
def create_lead(
    name: str,
    company: str,
    email: str,
    designation: str,
    product_id: str,
    interest_level: str = "Medium",
    interest_is_ai_estimated: int = 1,
    follow_up_status: str = "New Lead",
    ai_insight: str = "",
    notes: str = "",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    now = time.time()
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO leads(
                name, company, email, designation, product_id,
                interest_level, interest_is_ai_estimated, follow_up_status,
                ai_insight, notes, created_at, last_interaction_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                company,
                email,
                designation,
                product_id,
                interest_level,
                interest_is_ai_estimated,
                follow_up_status,
                ai_insight,
                notes,
                now,
                now,
            ),
        )
        lead_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        return dict(row)


def list_leads(
    search: str = "",
    product_id: str = "",
    status: str = "",
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    query = "SELECT * FROM leads WHERE 1=1"
    params: list[Any] = []
    if product_id and product_id != "all":
        query += " AND product_id = ?"
        params.append(product_id)
    if status and status != "all":
        query += " AND follow_up_status = ?"
        params.append(status)
    if search.strip():
        like = f"%{search.strip()}%"
        query += " AND (name LIKE ? OR company LIKE ? OR email LIKE ? OR designation LIKE ?)"
        params.extend([like, like, like, like])
    query += " ORDER BY last_interaction_at DESC"

    with get_conn(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        leads = [dict(r) for r in rows]
        for lead in leads:
            q_rows = conn.execute(
                "SELECT detected_intent FROM qa_logs WHERE lead_id = ? ORDER BY created_at DESC LIMIT 5",
                (lead["id"],),
            ).fetchall()
            lead["recent_intents"] = sorted({r["detected_intent"] for r in q_rows if r["detected_intent"]})
            lead["question_count"] = conn.execute(
                "SELECT COUNT(*) FROM qa_logs WHERE lead_id = ?",
                (lead["id"],),
            ).fetchone()[0]
        return leads


def get_lead_detail(lead_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        if not row:
            return None
        lead = dict(row)
        qa_rows = conn.execute(
            "SELECT * FROM qa_logs WHERE lead_id = ? ORDER BY created_at DESC",
            (lead_id,),
        ).fetchall()
        lead["questions"] = [dict(q) for q in qa_rows]
        job_rows = conn.execute(
            """
            SELECT job_id, title, product_id, presentation_style, status, filename, created_at
            FROM render_jobs
            WHERE product_id = ? AND (LOWER(COALESCE(company_name, '')) = LOWER(?) OR company_name = '')
            ORDER BY created_at DESC LIMIT 10
            """,
            (lead["product_id"], lead["company"]),
        ).fetchall()
        lead["demos"] = [dict(j) for j in job_rows]
        return lead


def update_lead(lead_id: int, db_path: Path = DB_PATH, **fields: Any) -> dict[str, Any] | None:
    if not fields:
        return get_lead_detail(lead_id, db_path)
    fields["last_interaction_at"] = time.time()
    cols = ", ".join(f"{k} = ?" for k in fields.keys())
    vals = list(fields.values()) + [lead_id]
    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE leads SET {cols} WHERE id = ?", vals)
    return get_lead_detail(lead_id, db_path)


def delete_lead(lead_id: int, db_path: Path = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        cur = conn.execute("DELETE FROM leads WHERE id = ?", (lead_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Q&A Logs, Activity Feed, Overview & Analytics (100% Real Data)
# ---------------------------------------------------------------------------
def log_qa(
    product_id: str,
    question: str,
    answer: str,
    detected_intent: str,
    grounded: bool,
    sources: list[dict[str, Any]],
    response_time_ms: int,
    lead_id: int | None = None,
    video_filename: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    now = time.time()
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO qa_logs(
                product_id, lead_id, question, answer, detected_intent,
                grounded, sources_json, response_time_ms, video_filename, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                product_id,
                lead_id,
                question,
                answer,
                detected_intent,
                1 if grounded else 0,
                json.dumps(sources),
                response_time_ms,
                video_filename,
                now,
            ),
        )
        if lead_id is not None:
            conn.execute("UPDATE leads SET last_interaction_at = ? WHERE id = ?", (now, lead_id))
        return int(cur.lastrowid)


def get_lead_questions(lead_id: int, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT question, detected_intent FROM qa_logs WHERE lead_id = ? ORDER BY created_at DESC",
            (lead_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def log_activity(
    event_type: str,
    summary: str,
    product_id: str | None = None,
    db_path: Path = DB_PATH,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO activity_logs(event_type, product_id, summary, created_at) VALUES (?, ?, ?, ?)",
            (event_type, product_id, summary, time.time()),
        )


def _list_real_mp4_files() -> list[dict[str, Any]]:
    if not OUTPUTS_DIR.exists():
        return []
    mp4s = [p for p in OUTPUTS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]
    mp4s.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "filename": p.name,
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "video_url": f"/outputs/{p.name}",
            "download_url": f"/api/videos/{p.name}/download",
            "modified_ts": p.stat().st_mtime,
        }
        for p in mp4s
    ]


def _build_7d_video_trend(conn: sqlite3.Connection, mp4_files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    today = datetime.now().date()
    days = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
    counts: dict[str, int] = {d.isoformat(): 0 for d in days}

    job_rows = conn.execute("SELECT created_at FROM render_jobs WHERE status = 'completed'").fetchall()
    if job_rows:
        for r in job_rows:
            day_key = datetime.fromtimestamp(float(r["created_at"])).date().isoformat()
            if day_key in counts:
                counts[day_key] += 1
    else:
        for f in mp4_files:
            day_key = datetime.fromtimestamp(float(f["modified_ts"])).date().isoformat()
            if day_key in counts:
                counts[day_key] += 1

    return [
        {"date": d.isoformat(), "label": d.strftime("%a"), "count": counts[d.isoformat()]}
        for d in days
    ]


def get_overview_metrics(product_filter: str = "all", db_path: Path = DB_PATH) -> dict[str, Any]:
    mp4_files = _list_real_mp4_files()
    with get_conn(db_path) as conn:
        doc_q = "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM documents"
        doc_params: tuple[Any, ...] = ()
        if product_filter != "all":
            doc_q += " WHERE product_id = ?"
            doc_params = (product_filter,)
        total_docs, total_chunks = conn.execute(doc_q, doc_params).fetchone()

        job_q = "SELECT COUNT(*) FROM render_jobs WHERE status = 'completed'"
        job_params: tuple[Any, ...] = ()
        if product_filter != "all":
            job_q += " AND product_id = ?"
            job_params = (product_filter,)
        completed_jobs = conn.execute(job_q, job_params).fetchone()[0]

        total_videos = completed_jobs if (completed_jobs > 0 or product_filter != "all") else len(mp4_files)

        lead_q = "SELECT COUNT(*) FROM leads"
        lead_params: tuple[Any, ...] = ()
        if product_filter != "all":
            lead_q += " WHERE product_id = ?"
            lead_params = (product_filter,)
        active_leads = conn.execute(lead_q, lead_params).fetchone()[0]

        qa_q = "SELECT COUNT(*) FROM qa_logs"
        qa_params: tuple[Any, ...] = ()
        if product_filter != "all":
            qa_q += " WHERE product_id = ?"
            qa_params = (product_filter,)
        total_questions = conn.execute(qa_q, qa_params).fetchone()[0]

        prod_rows = conn.execute(
            "SELECT product_id, COUNT(*) AS cnt FROM render_jobs WHERE status = 'completed' GROUP BY product_id"
        ).fetchall()
        product_demos = {r["product_id"]: r["cnt"] for r in prod_rows}

        recent_qa = conn.execute(
            "SELECT id, product_id, question, detected_intent, grounded, created_at FROM qa_logs ORDER BY created_at DESC LIMIT 5"
        ).fetchall()
        recent_activity = conn.execute(
            "SELECT event_type, product_id, summary, created_at FROM activity_logs ORDER BY created_at DESC LIMIT 8"
        ).fetchall()
        pending_leads = conn.execute(
            """
            SELECT id, name, company, designation, product_id, interest_level, follow_up_status, last_interaction_at
            FROM leads
            WHERE follow_up_status IN ('New Lead', 'Pending')
            ORDER BY last_interaction_at DESC LIMIT 5
            """
        ).fetchall()

        trend = _build_7d_video_trend(conn, mp4_files)

        return {
            "kpis": {
                "total_videos": int(total_videos),
                "total_documents": int(total_docs or 0),
                "total_chunks": int(total_chunks or 0),
                "active_leads": int(active_leads),
                "total_questions": int(total_questions),
            },
            "video_trend_7d": trend,
            "product_demos": product_demos,
            "recent_videos": mp4_files[:6],
            "recent_questions": [dict(r) for r in recent_qa],
            "recent_activity": [dict(r) for r in recent_activity],
            "pending_leads": [dict(r) for r in pending_leads],
        }


def get_analytics_metrics(db_path: Path = DB_PATH) -> dict[str, Any]:
    mp4_files = _list_real_mp4_files()
    with get_conn(db_path) as conn:
        total_jobs = conn.execute("SELECT COUNT(*) FROM render_jobs").fetchone()[0]
        completed_jobs = conn.execute("SELECT COUNT(*) FROM render_jobs WHERE status = 'completed'").fetchone()[0]
        failed_jobs = conn.execute("SELECT COUNT(*) FROM render_jobs WHERE status = 'failed'").fetchone()[0]
        success_rate = round((completed_jobs / total_jobs) * 100, 1) if total_jobs > 0 else (100.0 if mp4_files else 0.0)

        total_qa, avg_ms, grounded_cnt = conn.execute(
            "SELECT COUNT(*), COALESCE(AVG(response_time_ms), 0), COALESCE(SUM(grounded), 0) FROM qa_logs"
        ).fetchone()

        active_leads = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]

        intent_rows = conn.execute(
            "SELECT detected_intent, COUNT(*) AS cnt FROM qa_logs GROUP BY detected_intent ORDER BY cnt DESC"
        ).fetchall()
        top_q_rows = conn.execute(
            "SELECT question, product_id, detected_intent, COUNT(*) AS ask_count, MAX(created_at) AS last_asked FROM qa_logs GROUP BY LOWER(question), product_id ORDER BY ask_count DESC, last_asked DESC LIMIT 8"
        ).fetchall()
        prod_demo_rows = conn.execute(
            "SELECT product_id, COUNT(*) AS total, SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed FROM render_jobs GROUP BY product_id"
        ).fetchall()
        funnel_rows = conn.execute(
            "SELECT follow_up_status, COUNT(*) AS cnt FROM leads GROUP BY follow_up_status"
        ).fetchall()
        kb_usage_rows = conn.execute(
            "SELECT product_id, COUNT(*) AS docs, COALESCE(SUM(chunk_count), 0) AS chunks FROM documents GROUP BY product_id"
        ).fetchall()

        trend = _build_7d_video_trend(conn, mp4_files)
        recent_jobs = list_render_jobs(limit=15, db_path=db_path)

        return {
            "summary": {
                "videos_generated": int(completed_jobs if completed_jobs > 0 else len(mp4_files)),
                "successful_renders": int(completed_jobs),
                "failed_renders": int(failed_jobs),
                "render_success_rate": success_rate,
                "total_questions": int(total_qa or 0),
                "grounded_questions": int(grounded_cnt or 0),
                "avg_qa_response_ms": int(round(float(avg_ms or 0))),
                "active_leads": int(active_leads),
            },
            "daily_video_trend": trend,
            "product_wise_demos": [dict(r) for r in prod_demo_rows],
            "intent_breakdown": [dict(r) for r in intent_rows],
            "top_questions": [dict(r) for r in top_q_rows],
            "lead_funnel": [dict(r) for r in funnel_rows],
            "kb_usage": [dict(r) for r in kb_usage_rows],
            "recent_jobs": recent_jobs,
        }


# ---------------------------------------------------------------------------
# Workspace Settings
# ---------------------------------------------------------------------------
def get_settings(db_path: Path = DB_PATH) -> dict[str, str]:
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM workspace_settings").fetchall()
        result = dict(DEFAULT_SETTINGS)
        for r in rows:
            result[r["key"]] = r["value"]
        return result


def update_settings(updates: dict[str, Any], db_path: Path = DB_PATH) -> dict[str, str]:
    allowed = set(DEFAULT_SETTINGS.keys())
    with get_conn(db_path) as conn:
        for k, v in updates.items():
            if k in allowed:
                conn.execute(
                    "INSERT INTO workspace_settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (k, str(v)),
                )
    return get_settings(db_path)


# ---------------------------------------------------------------------------
# Custom & Built-In Product Workspaces
# ---------------------------------------------------------------------------
def list_products(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM products ORDER BY is_builtin DESC, created_at ASC"
        ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["personas"] = json.loads(d.pop("personas_json", "[]") or "[]")
            d["sample_questions"] = json.loads(d.pop("sample_questions_json", "[]") or "[]")
            result.append(d)
        return result


def get_product(product_key: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM products WHERE product_key = ?", (product_key,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["personas"] = json.loads(d.pop("personas_json", "[]") or "[]")
        d["sample_questions"] = json.loads(d.pop("sample_questions_json", "[]") or "[]")
        return d


def create_custom_product(
    product_key: str,
    name: str,
    industry: str,
    tagline: str,
    default_topic: str,
    personas: list[str],
    sample_questions: list[str],
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    now = time.time()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO products(
                product_key, name, industry, tagline, default_topic,
                personas_json, sample_questions_json, is_builtin, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                product_key,
                name,
                industry,
                tagline,
                default_topic,
                json.dumps(personas),
                json.dumps(sample_questions),
                now,
            ),
        )
    return get_product(product_key, db_path) or {}


def delete_custom_product(product_key: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM products WHERE product_key = ?", (product_key,)).fetchone()
        if not row:
            return None
        if int(row["is_builtin"]) == 1:
            raise ValueError("Built-in starter products cannot be deleted.")
        conn.execute("DELETE FROM chunks WHERE product_id = ?", (product_key,))
        conn.execute("DELETE FROM documents WHERE product_id = ?", (product_key,))
        conn.execute("DELETE FROM products WHERE product_key = ?", (product_key,))
        return dict(row)
