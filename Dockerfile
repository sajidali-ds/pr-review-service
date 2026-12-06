FROM python:3.15-slim


RUN groupadd --system --gid 10001 reviewer \
    && useradd --system --uid 10001 --gid reviewer --no-create-home --shell /usr/sbin/nologin reviewer

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1


COPY requirements.txt pyproject.toml ./
COPY app ./app
RUN pip install -r requirements.txt .
COPY alembic.ini ./
COPY migrations ./migrations

USER reviewer
EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 20 --no-server-header"]
