import os
from typing import Any, Dict, List, Optional
import psycopg
from psycopg.rows import dict_row

TOTAL_ER_BAYS = int(os.getenv("TOTAL_ER_BAYS", "16"))
ER_BAY_NAMES = [f"BAY-{i:02d}" for i in range(1, TOTAL_ER_BAYS + 1)]


def get_database_url() -> str:
    db_url = os.getenv("DATABASE_URL", "").strip()
    if not db_url:
        raise RuntimeError(
            "DATABASE_URL environment variable is not set. "
            "Set it to your PostgreSQL connection string (e.g., Render Internal Database URL)."
        )
    return db_url


def get_connection():
    db_url = get_database_url()
    if "localhost" not in db_url and "127.0.0.1" not in db_url and "sslmode=" not in db_url:
        sep = "&" if "?" in db_url else "?"
        db_url = f"{db_url}{sep}sslmode=require"
    return psycopg.connect(db_url, row_factory=dict_row)


def init_db() -> None:
    sql = """
    CREATE TABLE IF NOT EXISTS patient_queue (
        id SERIAL PRIMARY KEY,
        patient_code VARCHAR(32) NOT NULL UNIQUE,
        triage_level INTEGER NOT NULL CHECK (triage_level BETWEEN 1 AND 5),
        patient_age INTEGER NOT NULL CHECK (patient_age BETWEEN 0 AND 120),
        age_group VARCHAR(16) NOT NULL,
        patient_gender VARCHAR(32) NOT NULL,
        insurance_type VARCHAR(32) NOT NULL,
        chief_complaint VARCHAR(120) NOT NULL,
        department VARCHAR(80) NOT NULL,
        arrival_hour INTEGER NOT NULL CHECK (arrival_hour BETWEEN 0 AND 23),
        arrival_dayofweek VARCHAR(16) NOT NULL,
        arrival_month INTEGER NOT NULL CHECK (arrival_month BETWEEN 1 AND 12),
        wait_time_triage_min DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        predicted_wait_min DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        queue_status VARCHAR(20) NOT NULL DEFAULT 'WAITING',
        bay_number VARCHAR(20),
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE INDEX IF NOT EXISTS idx_patient_queue_status_triage
        ON patient_queue (queue_status, triage_level, created_at);
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()


def insert_patient_visit(record: Dict[str, Any]) -> Dict[str, Any]:
    sql = """
    INSERT INTO patient_queue (
        patient_code,
        triage_level,
        patient_age,
        age_group,
        patient_gender,
        insurance_type,
        chief_complaint,
        department,
        arrival_hour,
        arrival_dayofweek,
        arrival_month,
        wait_time_triage_min,
        predicted_wait_min,
        queue_status,
        bay_number
    )
    VALUES (
        %(patient_code)s,
        %(triage_level)s,
        %(patient_age)s,
        %(age_group)s,
        %(patient_gender)s,
        %(insurance_type)s,
        %(chief_complaint)s,
        %(department)s,
        %(arrival_hour)s,
        %(arrival_dayofweek)s,
        %(arrival_month)s,
        %(wait_time_triage_min)s,
        %(predicted_wait_min)s,
        'WAITING',
        NULL
    )
    RETURNING *;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, record)
            row = cur.fetchone()
        conn.commit()
    return dict(row)


def list_queue(status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    base_sql = """
    SELECT *
    FROM patient_queue
    """
    params: List[Any] = []
    if status_filter and status_filter.upper() != "ALL":
        base_sql += " WHERE queue_status = %s "
        params.append(status_filter.upper())
    else:
        base_sql += " WHERE queue_status IN ('WAITING', 'IN_TREATMENT') "

    base_sql += """
    ORDER BY
        CASE queue_status WHEN 'WAITING' THEN 1 WHEN 'IN_TREATMENT' THEN 2 ELSE 3 END,
        triage_level ASC,
        created_at ASC;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(base_sql, params)
            rows = cur.fetchall()
    return [dict(r) for r in rows]


def update_patient_status(
    patient_id: int,
    new_status: str,
    bay_number: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    normalized = new_status.upper()
    if normalized not in {"WAITING", "IN_TREATMENT", "DISCHARGED"}:
        raise ValueError("Invalid status. Must be WAITING, IN_TREATMENT, or DISCHARGED.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM patient_queue WHERE id = %s;", (patient_id,))
            existing = cur.fetchone()
            if not existing:
                return None

            assigned_bay: Optional[str] = None
            if normalized == "IN_TREATMENT":
                if bay_number:
                    assigned_bay = bay_number.strip().upper()
                else:
                    cur.execute(
                        """
                        SELECT bay_number
                        FROM patient_queue
                        WHERE queue_status = 'IN_TREATMENT' AND bay_number IS NOT NULL AND id != %s;
                        """,
                        (patient_id,),
                    )
                    occupied = {r["bay_number"] for r in cur.fetchall()}
                    for bay in ER_BAY_NAMES:
                        if bay not in occupied:
                            assigned_bay = bay
                            break
            else:
                assigned_bay = None

            cur.execute(
                """
                UPDATE patient_queue
                SET queue_status = %s,
                    bay_number = %s,
                    updated_at = NOW()
                WHERE id = %s
                RETURNING *;
                """,
                (normalized, assigned_bay, patient_id),
            )
            updated = cur.fetchone()
        conn.commit()
    return dict(updated) if updated else None


def get_kpis() -> Dict[str, Any]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*)::int AS total_intake,
                    COUNT(*) FILTER (WHERE queue_status = 'WAITING')::int AS waiting_count,
                    COUNT(*) FILTER (WHERE queue_status = 'IN_TREATMENT')::int AS in_treatment_count,
                    COALESCE(ROUND(AVG(predicted_wait_min)::numeric, 1), 0)::float AS avg_doctor_wait_min,
                    COUNT(DISTINCT bay_number) FILTER (
                        WHERE queue_status = 'IN_TREATMENT' AND bay_number IS NOT NULL
                    )::int AS occupied_bays
                FROM patient_queue;
                """
            )
            stats = dict(cur.fetchone())

    occupied = stats["occupied_bays"]
    occupancy_pct = round((occupied / TOTAL_ER_BAYS) * 100.0, 1) if TOTAL_ER_BAYS > 0 else 0.0

    return {
        "total_intake": stats["total_intake"],
        "waiting_count": stats["waiting_count"],
        "in_treatment_count": stats["in_treatment_count"],
        "avg_doctor_wait_min": stats["avg_doctor_wait_min"],
        "occupied_bays": occupied,
        "total_bays": TOTAL_ER_BAYS,
        "bay_occupancy_pct": occupancy_pct,
    }


def get_bays() -> Dict[str, Any]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, patient_code, triage_level, chief_complaint, department, bay_number, predicted_wait_min
                FROM patient_queue
                WHERE queue_status = 'IN_TREATMENT' AND bay_number IS NOT NULL;
                """
            )
            active_rows = cur.fetchall()

    bay_map = {r["bay_number"]: dict(r) for r in active_rows}
    bays = []
    for bay_name in ER_BAY_NAMES:
        patient = bay_map.get(bay_name)
        bays.append(
            {
                "bay_number": bay_name,
                "status": "OCCUPIED" if patient else "AVAILABLE",
                "patient": patient,
            }
        )
    return {
        "total_bays": TOTAL_ER_BAYS,
        "occupied_bays": len(bay_map),
        "available_bays": TOTAL_ER_BAYS - len(bay_map),
        "bays": bays,
    }


def get_analytics() -> Dict[str, Any]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    department,
                    COUNT(*)::int AS patient_count,
                    ROUND(AVG(predicted_wait_min)::numeric, 1)::float AS avg_predicted_wait_min
                FROM patient_queue
                GROUP BY department
                ORDER BY avg_predicted_wait_min DESC;
                """
            )
            by_department = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    triage_level,
                    COUNT(*)::int AS patient_count,
                    ROUND(AVG(predicted_wait_min)::numeric, 1)::float AS avg_predicted_wait_min
                FROM patient_queue
                GROUP BY triage_level
                ORDER BY triage_level ASC;
                """
            )
            by_triage = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT
                    arrival_hour,
                    COUNT(*)::int AS patient_count,
                    ROUND(AVG(predicted_wait_min)::numeric, 1)::float AS avg_predicted_wait_min
                FROM patient_queue
                GROUP BY arrival_hour
                ORDER BY arrival_hour ASC;
                """
            )
            by_hour = [dict(r) for r in cur.fetchall()]

    return {
        "by_department": by_department,
        "by_triage": by_triage,
        "by_hour": by_hour,
    }
