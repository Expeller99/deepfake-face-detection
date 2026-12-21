import time
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from service.dependencies import DbSession, Models
from service.logic import history
from service.logic.photo import MAX_BYTES, BadPhoto, read_photo
from service.schemas import ErrorResponse, ForwardResponse

router = APIRouter(tags=["Проверка фото"])


@router.post("/forward", summary="Проверить фото", responses={
    400: {"model": ErrorResponse, "description": "Файл не подходит: не JPEG или PNG, повреждён, слишком большой"},
    404: {"model": ErrorResponse, "description": "Нет модели с таким именем"}})
def forward(
    models: Models, db: DbSession,
    file: Annotated[UploadFile, File(description="Фото JPEG или PNG, до 10 МБ")],
    model: Annotated[str | None, Form(description="Имя из GET /models. Если не указано, берётся resnet18-aug")] = None,
) -> ForwardResponse:
    """Находит на фото лица и по каждому отвечает одним из трёх состояний:

    * `detected`: обнаружены признаки подделки, фото стоит проверить вручную;
    * `not_detected`: признаки не обнаружены, но подлинность это не гарантирует;
    * `insufficient_data`: лицо не найдено, слишком мелкое или повёрнуто в профиль.

    Предупреждения: `generated_faces_not_covered` (лицо, созданное целиком, модель может пропустить),
    `large_face` (на крупных лицах ложных тревог больше).

    Фото не сохраняется, в историю попадает только ответ.
    """
    name = model or models.default
    if name not in models.cards:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Нет модели {name}. Есть: {', '.join(models.cards)}")
    started = time.perf_counter()
    try:
        # Читаю на байт больше предела: этого хватает, чтобы заметить слишком большой файл
        rgb = read_photo(file.file.read(MAX_BYTES + 1))
    except BadPhoto as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from None
    result = models.predict(rgb, name)
    time_ms = round((time.perf_counter() - started) * 1000)
    row_id = history.save(db, result, time_ms)
    return ForwardResponse(id=row_id, model=result.model, threshold=result.threshold, reason=result.reason,
                           faces_found=result.faces_found, faces=result.faces, time_ms=time_ms)
