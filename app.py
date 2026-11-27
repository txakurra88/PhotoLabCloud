
import streamlit as st
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import io

st.set_page_config(
    page_title="PhotoLab Cloud",
    page_icon="🛰️",
    layout="wide"
)

st.title("🧪 PhotoLab Cloud")
st.caption("Редактор фотографий и лаборатория обработки спутниковых снимков")

tab1, tab2 = st.tabs([
    "📷 Обычные фотографии",
    "🛰️ ДЗЗ / GeoTIFF"
])


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def stretch_band(band, enabled=True):
    """Растяжение контраста с учетом NoData."""

    band = np.ma.asarray(band).astype(np.float32)
    mask = np.ma.getmaskarray(band)

    values = band.filled(0)

    valid = values[~mask & np.isfinite(values)]

    if valid.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)

    if enabled:
        low, high = np.percentile(valid, [2, 98])
    else:
        low, high = 0, 255

    if high <= low:
        high = low + 1

    result = (values - low) / (high - low)
    result = np.clip(result, 0, 1) * 255

    result[mask] = 0

    return result.astype(np.uint8)


def colorize_ndvi(ndvi):
    """Цветная визуализация NDVI."""

    stops = np.array([
        [-1.0,  40,  40, 120],
        [-0.2, 150, 110,  70],
        [ 0.0, 220, 210, 130],
        [ 0.2, 180, 210, 100],
        [ 0.4,  90, 180,  70],
        [ 0.6,  35, 130,  45],
        [ 1.0,   0,  75,  20]
    ], dtype=np.float32)

    values = np.clip(ndvi, -1, 1)

    output = np.zeros((*values.shape, 3), dtype=np.uint8)

    for channel in range(3):
        output[..., channel] = np.interp(
            values,
            stops[:, 0],
            stops[:, channel + 1]
        ).astype(np.uint8)

    return output


# ============================================================
# ВКЛАДКА 1. ОБЫЧНЫЕ ФОТОГРАФИИ
# ============================================================

with tab1:

    st.header("📷 Редактор фотографий")

    photo_file = st.file_uploader(
        "Загрузите фотографию",
        type=["jpg", "jpeg", "png", "webp"],
        key="photo_upload"
    )

    if photo_file:

        img = Image.open(photo_file).convert("RGB")

        st.subheader("Исходное изображение")
        st.image(img, use_container_width=True)

        st.divider()

        st.subheader("Настройки изображения")

        col1, col2, col3, col4 = st.columns(4)

        brightness = col1.slider(
            "Яркость",
            0.2, 2.0, 1.0, 0.05
        )

        contrast = col2.slider(
            "Контраст",
            0.2, 2.0, 1.0, 0.05
        )

        saturation = col3.slider(
            "Насыщенность",
            0.0, 2.0, 1.0, 0.05
        )

        sharpness = col4.slider(
            "Резкость",
            0.0, 3.0, 1.0, 0.05
        )

        edited = ImageEnhance.Brightness(img).enhance(brightness)
        edited = ImageEnhance.Contrast(edited).enhance(contrast)
        edited = ImageEnhance.Color(edited).enhance(saturation)
        edited = ImageEnhance.Sharpness(edited).enhance(sharpness)

        filter_choice = st.selectbox(
            "Фильтр",
            [
                "Оригинал",
                "Чёрно-белый",
                "Сепия",
                "Мягкое размытие"
            ]
        )

        if filter_choice == "Чёрно-белый":
            edited = edited.convert("L").convert("RGB")

        elif filter_choice == "Сепия":

            arr = np.asarray(edited, dtype=np.float32)

            matrix = np.array([
                [0.393, 0.769, 0.189],
                [0.349, 0.686, 0.168],
                [0.272, 0.534, 0.131]
            ])

            arr = arr @ matrix.T

            edited = Image.fromarray(
                np.uint8(np.clip(arr, 0, 255))
            )

        elif filter_choice == "Мягкое размытие":
            edited = edited.filter(
                ImageFilter.GaussianBlur(radius=2)
            )

        st.divider()

        st.subheader("Результат обработки")

        left, right = st.columns(2)

        left.image(img, caption="До", use_container_width=True)
        right.image(edited, caption="После", use_container_width=True)

        photo_buffer = io.BytesIO()
        edited.save(photo_buffer, format="JPEG", quality=95)

        st.download_button(
            "⬇️ Скачать обработанное фото",
            photo_buffer.getvalue(),
            "photolab_result.jpg",
            "image/jpeg"
        )

        st.divider()

        st.subheader("✂️ Удаление фона")

        if st.button("Удалить фон", key="remove_background"):

            try:
                from rembg import remove, new_session

                with st.spinner("Загружаю модель и удаляю фон..."):

                    session = new_session("u2net")

                    result = remove(
                        img.convert("RGBA"),
                        session=session
                    )

                st.image(
                    result,
                    caption="Изображение без фона",
                    use_container_width=True
                )

                png_buffer = io.BytesIO()
                result.save(png_buffer, format="PNG")

                st.download_button(
                    "⬇️ Скачать PNG без фона",
                    png_buffer.getvalue(),
                    "photolab_no_background.png",
                    "image/png"
                )

            except Exception as e:
                st.error(f"Ошибка удаления фона: {e}")


# ============================================================
# ВКЛАДКА 2. ДЗЗ / GEOTIFF
# ============================================================

with tab2:

    st.header("🛰️ Обработка спутниковых снимков")

    st.caption(
        "RGB-композиты, растяжение контраста и расчет NDVI"
    )

    tif_file = st.file_uploader(
        "Загрузите спутниковый GeoTIFF",
        type=["tif", "tiff"],
        key="tiff_upload"
    )

    if tif_file:

        try:
            import rasterio
            from rasterio.io import MemoryFile

            with MemoryFile(tif_file.getvalue()) as memfile:

                with memfile.open() as ds:

                    count = ds.count

                    st.subheader("Информация о снимке")

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Ширина", f"{ds.width} px")
                    c2.metric("Высота", f"{ds.height} px")
                    c3.metric("Каналы", count)

                    st.write("Типы данных:", ", ".join(ds.dtypes))

                    st.write(
                        "Цветовые метаданные:",
                        ", ".join(x.name for x in ds.colorinterp)
                    )

                    st.write("Система координат:", str(ds.crs or "Не указана"))

                    st.divider()

                    # ------------------------------------------------
                    # RGB
                    # ------------------------------------------------

                    st.subheader("🌈 RGB-композит")

                    color_names = [
                        item.name for item in ds.colorinterp
                    ]

                    if all(
                        name in color_names
                        for name in ["red", "green", "blue"]
                    ):

                        default_r = color_names.index("red") + 1
                        default_g = color_names.index("green") + 1
                        default_b = color_names.index("blue") + 1

                    elif count >= 3:

                        default_r = 1
                        default_g = 2
                        default_b = 3

                    else:

                        default_r = 1
                        default_g = 1
                        default_b = 1

                    bands = list(range(1, count + 1))

                    a, b, c = st.columns(3)

                    red_rgb = a.selectbox(
                        "Красный канал RGB",
                        bands,
                        index=default_r - 1,
                        key="rgb_red"
                    )

                    green_rgb = b.selectbox(
                        "Зелёный канал RGB",
                        bands,
                        index=default_g - 1,
                        key="rgb_green"
                    )

                    blue_rgb = c.selectbox(
                        "Синий канал RGB",
                        bands,
                        index=default_b - 1,
                        key="rgb_blue"
                    )

                    contrast_enabled = st.checkbox(
                        "Растяжение контраста (2–98 процентиль)",
                        value=True,
                        key="rgb_stretch"
                    )

                    if st.button(
                        "Показать RGB-композит",
                        type="primary"
                    ):

                        if count >= 3:

                            r = stretch_band(
                                ds.read(red_rgb, masked=True),
                                contrast_enabled
                            )

                            g = stretch_band(
                                ds.read(green_rgb, masked=True),
                                contrast_enabled
                            )

                            b = stretch_band(
                                ds.read(blue_rgb, masked=True),
                                contrast_enabled
                            )

                            rgb = np.stack([r, g, b], axis=-1)

                            rgb_image = Image.fromarray(
                                rgb,
                                mode="RGB"
                            )

                            st.session_state["rgb_result"] = rgb_image

                        else:

                            st.warning(
                                "Для RGB-композита нужны минимум 3 канала."
                            )

                    if "rgb_result" in st.session_state:

                        rgb_image = st.session_state["rgb_result"]

                        st.image(
                            rgb_image,
                            caption="RGB-композит",
                            use_container_width=True
                        )

                        rgb_buffer = io.BytesIO()
                        rgb_image.save(rgb_buffer, format="PNG")

                        st.download_button(
                            "⬇️ Скачать RGB",
                            rgb_buffer.getvalue(),
                            "photolab_rgb.png",
                            "image/png"
                        )

                    st.divider()

                    # ------------------------------------------------
                    # NDVI
                    # ------------------------------------------------

                    st.subheader("🌿 NDVI — индекс растительности")

                    st.write(
                        "Формула: NDVI = (NIR - RED) / (NIR + RED)"
                    )

                    if count >= 2:

                        col1, col2 = st.columns(2)

                        red_default = (
                            color_names.index("red") + 1
                            if "red" in color_names
                            else min(3, count)
                        )

                        nir_default = min(4, count)

                        red_ndvi = col1.selectbox(
                            "Red — красный канал",
                            bands,
                            index=red_default - 1,
                            key="ndvi_red"
                        )

                        nir_ndvi = col2.selectbox(
                            "NIR — ближний инфракрасный канал",
                            bands,
                            index=nir_default - 1,
                            key="ndvi_nir"
                        )

                        st.info(
                            "Укажи реальные номера каналов Red и NIR "
                            "для своего спутникового продукта. "
                            "Для обычного RGB-снимка NIR отсутствует."
                        )

                        if st.button(
                            "🌿 Рассчитать NDVI",
                            type="primary"
                        ):

                            red_data = ds.read(
                                red_ndvi,
                                masked=True
                            ).astype(np.float32)

                            nir_data = ds.read(
                                nir_ndvi,
                                masked=True
                            ).astype(np.float32)

                            red_array = red_data.filled(np.nan)
                            nir_array = nir_data.filled(np.nan)

                            denominator = nir_array + red_array

                            with np.errstate(
                                divide="ignore",
                                invalid="ignore"
                            ):

                                ndvi = (
                                    nir_array - red_array
                                ) / denominator

                            invalid = (
                                ~np.isfinite(ndvi)
                                | (np.abs(denominator) < 1e-10)
                                | np.ma.getmaskarray(red_data)
                                | np.ma.getmaskarray(nir_data)
                            )

                            ndvi[invalid] = np.nan

                            ndvi = np.clip(ndvi, -1, 1)

                            valid = ndvi[np.isfinite(ndvi)]

                            if valid.size == 0:

                                st.error(
                                    "Не удалось рассчитать NDVI. "
                                    "Проверь выбранные каналы."
                                )

                            else:

                                # Цветная визуализация
                                safe_ndvi = np.nan_to_num(
                                    ndvi,
                                    nan=-1.0
                                )

                                colored = colorize_ndvi(safe_ndvi)

                                colored[invalid] = [0, 0, 0]

                                ndvi_image = Image.fromarray(
                                    colored,
                                    mode="RGB"
                                )

                                st.session_state["ndvi_image"] = ndvi_image

                                st.session_state["ndvi_values"] = (
                                    float(np.min(valid)),
                                    float(np.mean(valid)),
                                    float(np.max(valid))
                                )

                                # Подготовка GeoTIFF
                                profile = ds.profile.copy()

                                profile.update(
                                    driver="GTiff",
                                    count=1,
                                    dtype="float32",
                                    nodata=-9999.0,
                                    compress="deflate"
                                )

                                ndvi_export = np.where(
                                    invalid,
                                    -9999.0,
                                    ndvi
                                ).astype(np.float32)

                                ndvi_mem = io.BytesIO()

                                with rasterio.MemoryFile() as output_mem:

                                    with output_mem.open(
                                        **profile
                                    ) as output_ds:

                                        output_ds.write(
                                            ndvi_export,
                                            1
                                        )

                                    ndvi_mem.write(
                                        output_mem.read()
                                    )

                                st.session_state["ndvi_geotiff"] = (
                                    ndvi_mem.getvalue()
                                )

                        if "ndvi_image" in st.session_state:

                            st.divider()

                            st.subheader("Результат NDVI")

                            st.image(
                                st.session_state["ndvi_image"],
                                caption="Цветная карта NDVI",
                                use_container_width=True
                            )

                            minimum, average, maximum = (
                                st.session_state["ndvi_values"]
                            )

                            m1, m2, m3 = st.columns(3)

                            m1.metric("Минимум", f"{minimum:.3f}")
                            m2.metric("Среднее", f"{average:.3f}")
                            m3.metric("Максимум", f"{maximum:.3f}")

                            png_buffer = io.BytesIO()

                            st.session_state["ndvi_image"].save(
                                png_buffer,
                                format="PNG"
                            )

                            st.download_button(
                                "⬇️ Скачать цветную карту NDVI",
                                png_buffer.getvalue(),
                                "photolab_ndvi.png",
                                "image/png"
                            )

                            st.download_button(
                                "⬇️ Скачать NDVI GeoTIFF",
                                st.session_state["ndvi_geotiff"],
                                "photolab_ndvi.tif",
                                "image/tiff"
                            )

                    else:

                        st.warning(
                            "Для расчета NDVI необходимы "
                            "как минимум два канала."
                        )

        except Exception as e:

            st.error(
                f"Ошибка обработки GeoTIFF: {e}"
            )

            st.exception(e)


# ============================================================
# ПОДВАЛ
# ============================================================

st.divider()

st.caption(
    "PhotoLab Cloud | Image Processing & Remote Sensing"
)
