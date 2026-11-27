
import streamlit as st
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import io

st.set_page_config(page_title="PhotoLab Cloud", layout="wide")
st.title("🧪 PhotoLab Cloud")
st.caption("Редактор фотографий и обработка спутниковых GeoTIFF")

tab1, tab2 = st.tabs(["📷 Фото", "🛰️ ДЗЗ / GeoTIFF"])

# ==================================================
# ФОТО
# ==================================================

with tab1:
    file = st.file_uploader(
        "Загрузите фотографию",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, caption="Исходное фото", use_container_width=True)

        a, b, c, d = st.columns(4)

        br = a.slider("Яркость", 0.2, 2.0, 1.0, 0.05)
        co = b.slider("Контраст", 0.2, 2.0, 1.0, 0.05)
        sa = c.slider("Насыщенность", 0.0, 2.0, 1.0, 0.05)
        sh = d.slider("Резкость", 0.0, 3.0, 1.0, 0.05)

        edited = ImageEnhance.Brightness(img).enhance(br)
        edited = ImageEnhance.Contrast(edited).enhance(co)
        edited = ImageEnhance.Color(edited).enhance(sa)
        edited = ImageEnhance.Sharpness(edited).enhance(sh)

        choice = st.selectbox(
            "Фильтр",
            ["Оригинал", "Чёрно-белый", "Сепия", "Мягкое размытие"]
        )

        if choice == "Чёрно-белый":
            edited = edited.convert("L").convert("RGB")

        elif choice == "Сепия":
            ar = np.asarray(edited, dtype=np.float32)
            matrix = np.array([
                [0.393, 0.769, 0.189],
                [0.349, 0.686, 0.168],
                [0.272, 0.534, 0.131]
            ])
            edited = Image.fromarray(
                np.uint8(np.clip(ar @ matrix.T, 0, 255))
            )

        elif choice == "Мягкое размытие":
            edited = edited.filter(ImageFilter.GaussianBlur(2))

        st.image(edited, caption="Результат", use_container_width=True)

        buf = io.BytesIO()
        edited.save(buf, format="JPEG", quality=95)

        st.download_button(
            "Скачать фото",
            buf.getvalue(),
            "photolab_result.jpg",
            "image/jpeg"
        )

        st.divider()
        st.subheader("Удаление фона")

        if st.button("Удалить фон"):
            try:
                from rembg import remove, new_session

                with st.spinner("Обработка изображения..."):
                    session = new_session("u2net")
                    out = remove(img.convert("RGBA"), session=session)

                st.image(out, caption="Фото без фона")

                png = io.BytesIO()
                out.save(png, format="PNG")

                st.download_button(
                    "Скачать PNG",
                    png.getvalue(),
                    "photolab_cutout.png",
                    "image/png"
                )

            except Exception as e:
                st.error(f"Ошибка удаления фона: {e}")


# ==================================================
# ДЗЗ / GEOTIFF
# ==================================================

with tab2:
    upload = st.file_uploader(
        "Загрузить спутниковый GeoTIFF",
        type=["tif", "tiff"],
        key="geotiff"
    )

    if upload:
        try:
            import rasterio
            from rasterio.io import MemoryFile
            from rasterio.enums import ColorInterp

            with MemoryFile(upload.getvalue()) as mf:
                with mf.open() as ds:

                    count = ds.count

                    st.subheader("Информация о снимке")

                    st.write(f"Размер: {ds.width} × {ds.height}")
                    st.write(f"Количество каналов: {count}")
                    st.write(f"Форматы каналов: {', '.join(ds.dtypes)}")
                    st.write(
                        "Цветовые каналы: "
                        + ", ".join(str(x.name) for x in ds.colorinterp)
                    )

                    # Определяем RGB по метаданным TIFF
                    color_names = [x.name for x in ds.colorinterp]

                    if all(x in color_names for x in ["red", "green", "blue"]):
                        default_r = color_names.index("red") + 1
                        default_g = color_names.index("green") + 1
                        default_b = color_names.index("blue") + 1
                    elif count >= 3:
                        default_r, default_g, default_b = 1, 2, 3
                    else:
                        default_r = default_g = default_b = 1

                    st.divider()
                    st.subheader("Отображение снимка")

                    stretch = st.checkbox(
                        "Растянуть контраст (Percentile Stretch)",
                        value=any(x != "uint8" for x in ds.dtypes)
                    )

                    def prepare_band(index):
                        band = ds.read(index, masked=True)
                        values = band.filled(0).astype(np.float32)
                        mask = np.ma.getmaskarray(band)

                        valid = values[~mask]
                        if valid.size == 0:
                            return np.zeros(values.shape, dtype=np.uint8)

                        if stretch:
                            lo, hi = np.percentile(valid, [2, 98])

                            if hi <= lo:
                                hi = lo + 1

                            result = (values - lo) / (hi - lo) * 255
                            result = np.clip(result, 0, 255)
                        else:
                            result = np.clip(values, 0, 255)

                        result[mask] = 0
                        return result.astype(np.uint8)

                    if count >= 3:
                        st.markdown("**Выбор каналов RGB**")

                        a, b, c = st.columns(3)

                        bands = list(range(1, count + 1))

                        red = a.selectbox(
                            "Красный канал",
                            bands,
                            index=default_r - 1
                        )

                        green = b.selectbox(
                            "Зелёный канал",
                            bands,
                            index=default_g - 1
                        )

                        blue = c.selectbox(
                            "Синий канал",
                            bands,
                            index=default_b - 1
                        )

                        if st.button("Показать RGB", type="primary"):
                            rgb = np.stack([
                                prepare_band(red),
                                prepare_band(green),
                                prepare_band(blue)
                            ], axis=-1)

                            result = Image.fromarray(rgb, mode="RGB")

                            st.image(
                                result,
                                caption="RGB-композит",
                                use_container_width=True
                            )

                            output = io.BytesIO()
                            result.save(output, format="PNG")

                            st.download_button(
                                "Скачать обработанный снимок",
                                output.getvalue(),
                                "photolab_rgb.png",
                                "image/png"
                            )

                    else:
                        st.info(
                            "В файле один канал. "
                            "Показ доступен в градациях серого."
                        )

                        if st.button("Показать снимок", type="primary"):
                            gray = prepare_band(1)
                            result = Image.fromarray(gray, mode="L")

                            st.image(
                                result,
                                caption="Одноканальный снимок",
                                use_container_width=True
                            )

                            output = io.BytesIO()
                            result.save(output, format="PNG")

                            st.download_button(
                                "Скачать снимок",
                                output.getvalue(),
                                "photolab_gray.png",
                                "image/png"
                            )

        except Exception as e:
            st.error(f"Ошибка обработки GeoTIFF: {e}")

