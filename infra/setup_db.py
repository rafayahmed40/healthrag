"""Run init.sql against Postgres — idempotent."""
import psycopg2
from config import settings

conn = psycopg2.connect(
    host=settings.postgres_host,
    port=settings.postgres_port,
    dbname=settings.postgres_db,
    user=settings.postgres_user,
    password=settings.postgres_password,
)
conn.autocommit = True

with open("infra/postgres/init.sql") as f:
    sql = f.read()

with conn.cursor() as cur:
    cur.execute(sql)

conn.close()
print("Database schema initialised.")
