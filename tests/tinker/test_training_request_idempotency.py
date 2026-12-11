"""Tests that retried training writes execute only once."""

import asyncio

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from skyrl.tinker import api, types
from skyrl.tinker.api import create_future
from skyrl.tinker.db_models import FutureDB, ModelDB, SessionDB, enable_sqlite_wal


def optim_input(learning_rate: float = 1e-4) -> types.OptimStepInput:
    return types.OptimStepInput(
        adam_params=types.AdamParams(
            learning_rate=learning_rate,
            beta1=0.9,
            beta2=0.95,
            eps=1e-12,
            weight_decay=0.0,
        )
    )


@pytest.mark.asyncio
async def test_training_request_retry_returns_original_future(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tinker.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine) as session:
        original_id = await create_future(session, types.RequestType.OPTIM_STEP, "model_1", optim_input(), seq_id=7)
        await session.commit()

    async with AsyncSession(engine) as session:
        retry_id = await create_future(session, types.RequestType.OPTIM_STEP, "model_1", optim_input(), seq_id=7)
        await session.commit()
        futures = (await session.exec(select(FutureDB))).all()

    assert retry_id == original_id
    assert len(futures) == 1
    assert futures[0].seq_id == 7
    await engine.dispose()


@pytest.mark.asyncio
async def test_training_request_sequence_reuse_with_new_payload_fails(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tinker.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine) as session:
        await create_future(session, types.RequestType.OPTIM_STEP, "model_1", optim_input(), seq_id=7)
        await session.commit()

    async with AsyncSession(engine) as session:
        with pytest.raises(HTTPException, match="sequence number was reused") as error:
            await create_future(session, types.RequestType.OPTIM_STEP, "model_1", optim_input(2e-4), seq_id=7)

    assert error.value.status_code == 409
    await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_training_request_types_cannot_reuse_sequence(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tinker.db'}")
    enable_sqlite_wal(engine.sync_engine)
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    start = asyncio.Event()

    async def create(request_type, request_data):
        async with AsyncSession(engine) as session:
            await start.wait()
            try:
                request_id = await create_future(session, request_type, "model_1", request_data, seq_id=7)
                await session.commit()
                return request_id
            except HTTPException as error:
                return error

    requests = [
        asyncio.create_task(
            create(
                types.RequestType.FORWARD_BACKWARD,
                types.ForwardBackwardInput(data=[], loss_fn="cross_entropy"),
            )
        ),
        asyncio.create_task(create(types.RequestType.OPTIM_STEP, optim_input())),
    ]
    start.set()
    results = await asyncio.gather(*requests)

    successes = [result for result in results if isinstance(result, int)]
    conflicts = [result for result in results if isinstance(result, HTTPException)]
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert conflicts[0].status_code == 409
    assert "sequence number was reused" in conflicts[0].detail

    async with AsyncSession(engine) as session:
        futures = (await session.exec(select(FutureDB))).all()
    assert len(futures) == 1
    assert futures[0].request_id == successes[0]
    assert futures[0].seq_id == 7
    await engine.dispose()


@pytest.mark.asyncio
async def test_training_requests_without_sequence_numbers_remain_distinct(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tinker.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine) as session:
        first_id = await create_future(session, types.RequestType.OPTIM_STEP, "model_1", optim_input())
        second_id = await create_future(session, types.RequestType.OPTIM_STEP, "model_1", optim_input())
        await session.commit()
        futures = (await session.exec(select(FutureDB))).all()

    # Two identical requests for one model, both with seq_id NULL, must not collide on
    # the futures (model_id, seq_id) constraint: SQL counts NULLs as distinct. That is
    # what keeps clients which send no seq_id on the pre-idempotency behaviour.
    assert second_id != first_id
    assert len(futures) == 2
    assert [future.seq_id for future in futures] == [None, None]
    await engine.dispose()


@pytest.mark.asyncio
async def test_load_that_loses_the_model_creation_race_backs_off(tmp_path, monkeypatch):
    """A session-addressed LoadWeightsRequest that finds no model, but whose model another
    request creates before it inserts, backs off to the retry path without a second model."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'tinker.db'}")
    enable_sqlite_wal(engine.sync_engine)
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    lora_config = types.LoraConfig(rank=8, alpha=32.0, seed=0)
    async with AsyncSession(engine) as session:
        session.add(SessionDB(session_id="session_1", sdk_version="0.41.0"))
        source_request_id = await create_future(
            session,
            types.RequestType.CREATE_MODEL,
            "model_1",
            types.CreateModelInput(lora_config=lora_config, model_role="policy"),
        )
        session.add(
            ModelDB(
                model_id="model_1",
                base_model="base",
                lora_config=lora_config.model_dump(),
                status="created",
                request_id=source_request_id,
                session_id="session_1",
            )
        )
        await session.commit()

    request = api.LoadWeightsRequest(session_id="session_1", model_seq_id=0, path="tinker://model_1/weights/step")
    get_model = api.get_model

    async def create_from_other_request(session, model_id):
        # Runs after this request found no model: another request creates it and commits first.
        monkeypatch.setattr(api, "get_model", get_model)
        async with AsyncSession(engine) as other:
            assert await api._create_model_for_load(other, request, "session_1:train:0", "model_1")
            await other.commit()
        return await get_model(session, model_id)

    monkeypatch.setattr(api, "get_model", create_from_other_request)
    async with AsyncSession(engine) as session:
        assert not await api._create_model_for_load(session, request, "session_1:train:0", "model_1")
        await session.commit()

    async with AsyncSession(engine) as session:
        models = (await session.exec(select(ModelDB).where(ModelDB.model_id == "session_1:train:0"))).all()
        creates = (await session.exec(select(FutureDB).where(FutureDB.model_id == "session_1:train:0"))).all()
    assert len(models) == 1
    assert [future.request_type for future in creates] == [types.RequestType.CREATE_MODEL]
    await engine.dispose()
