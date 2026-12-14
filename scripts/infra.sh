#!/usr/bin/env bash
# Starts a local PostgreSQL 16 (with pgvector) on :5433 and Redis on :6380. For a laptop, prefer: docker compose up -d
set -e
PGBIN=/usr/lib/postgresql/16/bin
DATA=${PGDATA:-/var/lib/agentnet-pg}
run_pg() { if [ "$(id -u)" = 0 ]; then runuser -u postgres -- "$@"; else "$@"; fi; }
if [ ! -d "$DATA/base" ]; then
  mkdir -p "$DATA"; [ "$(id -u)" = 0 ] && chown postgres "$DATA"
  run_pg $PGBIN/initdb -D "$DATA" -E UTF8 --locale=C.UTF-8 -A trust -U postgres >/dev/null
fi
run_pg $PGBIN/pg_ctl -D "$DATA" -o "-p 5433 -c listen_addresses=127.0.0.1" -l "$DATA/log" -w start >/dev/null 2>&1 || true
psql -h 127.0.0.1 -p 5433 -U postgres -tc "SELECT 1 FROM pg_database WHERE datname='agentnet'" | grep -q 1 || psql -h 127.0.0.1 -p 5433 -U postgres -qc "CREATE DATABASE agentnet ENCODING 'UTF8' TEMPLATE template0 LC_COLLATE 'C.UTF-8' LC_CTYPE 'C.UTF-8'"
redis-cli -p 6380 ping >/dev/null 2>&1 || redis-server --port 6380 --daemonize yes --save "" >/dev/null
echo "postgres :5433 ok, redis :6380 ok"
