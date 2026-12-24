from fastapi import APIRouter, Response, status

from service.dependencies import DbSession, Models
from service.logic import history
from service.schemas import HealthResponse, InfoResponse, ModelInfo

router = APIRouter(tags=["О сервисе"])


@router.get("/info", summary="Что это за сервис")
def info(models: Models) -> InfoResponse:
    """Назначение, данные, модели и честный список того, чего сервис не умеет."""
    return InfoResponse(
        name="Детекция дипфейков на фото лиц",
        purpose="Первый быстрый фильтр для модератора: есть ли на фото признаки подмены лица. "
                "Ответ это повод проверить фото вручную, а не приговор.",
        how_it_works="Детектор YuNet находит лица, каждое лицо выравнивается по пяти точкам, "
                     "ResNet-18 ставит ему балл, балл сравнивается с порогом модели.",
        dataset="OpenForensics (ICCV 2021, CC BY 4.0): настоящие фото и подмена лица на них",
        default_model=models.default,
        models=list(models.cards),
        limitations=[
            "Балл модели не является вероятностью подделки.",
            "Модель училась на одном способе подмены лица.",
            "На чужом наборе DeepFakeFace с другими генераторами она угадывает почти как монетка (AUC около 0,5).",
            "Лицо, созданное целиком, модель может пропустить: шва от вклейки у него нет.",
            "Если в кадр рядом с настоящим лицом попал подменённый сосед, ложных тревог больше.",
            "Лица меньше 64 px и лица в профиль сервис не проверяет.",
            "Профиль определяется грубо, по пяти точкам: часть таких лиц сервис всё же проверит.",
        ])


@router.get("/health", summary="Готов ли сервис к работе", responses={503: {"model": HealthResponse}})
def health(models: Models, db: DbSession, response: Response) -> HealthResponse:
    """200, если база отвечает и модели загружены. Иначе 503."""
    database = history.database_ok(db)
    if not database:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="ok" if database else "unavailable", database=database,
                          models_loaded=list(models.cards))


@router.get("/models", summary="Модели, их пороги и качество")
def list_models(models: Models) -> list[ModelInfo]:
    """Качество измерено на лицах OpenForensics, которых не было в обучении."""
    return list(models.cards.values())
