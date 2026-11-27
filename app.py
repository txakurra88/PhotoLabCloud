import streamlit as st
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import io
st.set_page_config(page_title="PhotoLab Cloud",layout="wide")
st.title("🧪 PhotoLab Cloud")
st.caption("Обработка фотографий и спутниковых GeoTIFF")
tab1,tab2=st.tabs(["📷 Фото","🛰️ ДЗЗ / GeoTIFF"])
with tab1:
    file=st.file_uploader("Загрузите изображение",type=["jpg","jpeg","png","webp"])
    if file:
        img=Image.open(file).convert("RGB")
        st.image(img,caption="Исходное изображение",use_container_width=True)
        a,b,c,d=st.columns(4)
        br=a.slider("Яркость",.2,2.,1.,.05); co=b.slider("Контраст",.2,2.,1.,.05)
        sa=c.slider("Насыщенность",0.,2.,1.,.05); sh=d.slider("Резкость",0.,3.,1.,.05)
        edited=ImageEnhance.Brightness(img).enhance(br)
        edited=ImageEnhance.Contrast(edited).enhance(co)
        edited=ImageEnhance.Color(edited).enhance(sa)
        edited=ImageEnhance.Sharpness(edited).enhance(sh)
        choice=st.selectbox("Фильтр",["Оригинал","Чёрно-белый","Сепия","Мягкое размытие"])
        if choice=="Чёрно-белый": edited=edited.convert("L").convert("RGB")
        elif choice=="Сепия":
            ar=np.asarray(edited,dtype=np.float32); m=np.array([[.393,.769,.189],[.349,.686,.168],[.272,.534,.131]])
            edited=Image.fromarray(np.uint8(np.clip(ar@m.T,0,255)))
        elif choice=="Мягкое размытие": edited=edited.filter(ImageFilter.GaussianBlur(2))
        st.image(edited,caption="Результат",use_container_width=True)
        buf=io.BytesIO();edited.save(buf,format="JPEG",quality=95)
        st.download_button("Скачать фото",buf.getvalue(),"photolab_result.jpg","image/jpeg")
        st.divider(); st.subheader("Удаление фона")
        if st.button("Удалить фон"):
            try:
                from rembg import remove,new_session
                with st.spinner("Загружаю модель и обрабатываю..."):
                    out=remove(img.convert("RGBA"),session=new_session("u2net"))
                st.image(out,caption="PNG без фона")
                b=io.BytesIO();out.save(b,format="PNG")
                st.download_button("Скачать PNG",b.getvalue(),"photolab_cutout.png","image/png")
            except Exception as e: st.error(f"Ошибка: {e}")
with tab2:
    upload=st.file_uploader("Загрузить GeoTIFF",type=["tif","tiff"],key="tif")
    if upload:
        try:
            import rasterio
            from rasterio.io import MemoryFile
            with MemoryFile(upload.getvalue()) as mf:
                with mf.open() as ds:
                    count=ds.count; st.write(f"Каналов: {count}; размер: {ds.width}×{ds.height}")
                    def stretch(x):
                        x=np.nan_to_num(x.astype(np.float32)); lo,hi=np.percentile(x,[2,98])
                        if hi<=lo:hi=lo+1
                        return np.uint8(np.clip((x-lo)/(hi-lo)*255,0,255))
                    x,y,z=st.columns(3)
                    r=x.number_input("RGB красный",1,count,min(3,count)); g=y.number_input("RGB зелёный",1,count,min(2,count)); bl=z.number_input("RGB синий",1,count,1)
                    if st.button("Показать RGB"):
                        rgb=np.stack([stretch(ds.read(int(r))),stretch(ds.read(int(g))),stretch(ds.read(int(bl)))],axis=-1)
                        st.image(rgb,caption="RGB-композит")
                    st.subheader("NDVI")
                    red=st.number_input("Red канал",1,count,min(3,count),key="red"); nir=st.number_input("NIR канал",1,count,min(4,count),key="nir")
                    if st.button("Рассчитать NDVI"):
                        rb=ds.read(int(red)).astype(np.float32); nb=ds.read(int(nir)).astype(np.float32)
                        nd=(nb-rb)/(nb+rb+1e-6); nd=np.nan_to_num(nd,nan=0,posinf=0,neginf=0); nd=np.clip(nd,-1,1)
                        st.image(np.uint8((nd+1)*127.5),caption="NDVI — визуализация")
        except Exception as e: st.error(f"Ошибка GeoTIFF: {e}")
