from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings, load_settings
from app.model_runtime import BodyTypeModel
from app.routes import router


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = settings or load_settings()
        model = BodyTypeModel(config.model_dir)
        engine = create_engine(config.database_url, pool_pre_ping=True)
        app.state.settings = config
        app.state.model = model
        app.state.sessions = sessionmaker(bind=engine)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="Vehicle Body Classifier", version="2.0.0", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
