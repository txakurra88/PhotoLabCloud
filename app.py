import gradio as gr
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from rembg import remove, new_session
import io, os

_session = None
def get_session():
    global _session
    if _session is None:
        _session = new_session("u2net")
    return _session

def remove_bg(img):
    if img is None: return None
    return remove(img.convert("RGBA"), session=get_session())

def blur_bg(img, radius):
    if img is None: return None
    img=img.convert("RGB")
    cutout=remove(img.convert("RGBA"),session=get_session())
    fg=cutout.convert("RGBA")
    bg=img.filter(ImageFilter.GaussianBlur(radius=int(radius))).convert("RGBA")
    if fg.size != bg.size: fg=fg.resize(bg.size)
    return Image.alpha_composite(bg,fg).convert("RGB")

def adjust(img,b,c,s,sh):
    if img is None:return None
    img=img.convert("RGB")
    img=ImageEnhance.Brightness(img).enhance(b)
    img=ImageEnhance.Contrast(img).enhance(c)
    img=ImageEnhance.Color(img).enhance(s)
    img=ImageEnhance.Sharpness(img).enhance(sh)
    return img

def filt(img, choice):
    if img is None:return None
    img=img.convert("RGB")
    if choice=="Чёрно-белый": return img.convert("L").convert("RGB")
    if choice=="Сепия":
        a=np.array(img,dtype=np.float32)
        m=np.array([[.393,.769,.189],[.349,.686,.168],[.272,.534,.131]])
        return Image.fromarray(np.uint8(np.clip(a @ m.T,0,255)))
    if choice=="Мягкое размытие": return img.filter(ImageFilter.GaussianBlur(2))
    return img

def read_tif(file):
    if not file:return None
    import rasterio
    with rasterio.open(file) as ds:
        arr=ds.read()
    return arr

def stretch_band(b):
    b=np.nan_to_num(b.astype(np.float32))
    lo,hi=np.percentile(b,[2,98])
    if hi<=lo: hi=lo+1
    return np.uint8(np.clip((b-lo)/(hi-lo)*255,0,255))

def rgb_view(file,r,g,b):
    if not file:return None
    import rasterio
    with rasterio.open(file) as ds:
        data=ds.read([int(r),int(g),int(b)]).astype(np.float32)
    rgb=np.stack([stretch_band(x) for x in data])
    return Image.fromarray(np.moveaxis(rgb,0,2))

def ndvi_view(file,red,nir):
    if not file:return None
    import rasterio
    with rasterio.open(file) as ds:
        data=ds.read([int(red),int(nir)]).astype(np.float32)
        redband,nirband=data
        ndvi=(nirband-redband)/(nirband+redband+1e-6)
    ndvi=np.nan_to_num(ndvi,nan=0,posinf=0,neginf=0)
    ndvi=np.clip(ndvi,-1,1)
    # Simple palette visualization
    scaled=np.uint8((ndvi+1)*127.5)
    return Image.fromarray(scaled).convert("RGB")

with gr.Blocks(title="PhotoLab Cloud",theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧪 PhotoLab Cloud\nОбработка фотографий и спутниковых снимков")
    with gr.Tab("📷 Обычные фотографии"):
        inp=gr.Image(type="pil",label="Исходная фотография")
        with gr.Row():
            btn_remove=gr.Button("Удалить фон")
            radius=gr.Slider(1,30,10,step=1,label="Размытие фона")
            btn_blur=gr.Button("Размыть фон")
        out_bg=gr.Image(label="Результат")
        btn_remove.click(remove_bg,inp,out_bg)
        btn_blur.click(blur_bg,[inp,radius],out_bg)
        with gr.Accordion("Настройки изображения",open=True):
            with gr.Row():
                brightness=gr.Slider(.2,2,1,step=.05,label="Яркость")
                contrast=gr.Slider(.2,2,1,step=.05,label="Контраст")
                saturation=gr.Slider(.0,2,1,step=.05,label="Насыщенность")
                sharp=gr.Slider(.0,3,1,step=.05,label="Резкость")
            btn_adj=gr.Button("Применить настройки")
            out_adj=gr.Image(label="Настроенное изображение")
            btn_adj.click(adjust,[inp,brightness,contrast,saturation,sharp],out_adj)
        filter_choice=gr.Dropdown(["Оригинал","Чёрно-белый","Сепия","Мягкое размытие"],value="Оригинал",label="Фильтр")
        btn_filter=gr.Button("Применить фильтр")
        out_filter=gr.Image(label="Фильтр")
        btn_filter.click(filt,[inp,filter_choice],out_filter)
    with gr.Tab("🛰️ ДЗЗ / GeoTIFF"):
        tif=gr.File(label="Загрузить GeoTIFF",file_types=[".tif",".tiff"])
        gr.Markdown("### RGB-композит\nВыберите номера каналов (начиная с 1).")
        with gr.Row():
            red=gr.Number(value=3,precision=0,label="Красный канал")
            green=gr.Number(value=2,precision=0,label="Зелёный канал")
            blue=gr.Number(value=1,precision=0,label="Синий канал")
        btn_rgb=gr.Button("Создать RGB")
        rgb_out=gr.Image(label="RGB")
        btn_rgb.click(rgb_view,[tif,red,green,blue],rgb_out)
        gr.Markdown("### NDVI")
        with gr.Row():
            ndvi_red=gr.Number(value=3,precision=0,label="Red канал")
            ndvi_nir=gr.Number(value=4,precision=0,label="NIR канал")
        btn_ndvi=gr.Button("Рассчитать NDVI (визуализация)")
        ndvi_out=gr.Image(label="NDVI")
        btn_ndvi.click(ndvi_view,[tif,ndvi_red,ndvi_nir],ndvi_out)
    gr.Markdown("⚠️ Для GeoTIFF с другой схемой каналов измените номера каналов. NDVI здесь отображается в упрощённой шкале.")

demo.launch()
