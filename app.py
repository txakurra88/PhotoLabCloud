st.divider()
st.subheader("🌿 NDVI — индекс растительности")

if count >= 4:
    a, b = st.columns(2)

    red_band = a.selectbox(
        "Red канал для NDVI",
        range(1, count + 1),
        index=2,
        key="ndvi_red"
    )

    nir_band = b.selectbox(
        "NIR канал для NDVI",
        range(1, count + 1),
        index=3,
        key="ndvi_nir"
    )

    if st.button("Рассчитать NDVI"):
        red_data = ds.read(red_band, masked=True).astype(np.float32)
        nir_data = ds.read(nir_band, masked=True).astype(np.float32)

        denominator = nir_data + red_data

        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (nir_data - red_data) / denominator

        ndvi = np.ma.masked_invalid(ndvi)
        ndvi = np.ma.clip(ndvi, -1, 1)

        # Цветовая визуализация
        values = ndvi.filled(-1)
        normalized = ((values + 1) / 2 * 255).astype(np.uint8)

        result = Image.fromarray(normalized, mode="L")

        st.image(result, caption="NDVI", use_container_width=True)

        output = io.BytesIO()
        result.save(output, format="PNG")

        st.download_button(
            "Скачать NDVI",
            output.getvalue(),
            "photolab_ndvi.png",
            "image/png"
        )
else:
    st.warning("Для NDVI необходимы каналы Red и NIR.")
