<img src="assets/logo.png" alt="2H PRO" height="80">

# Conversor LAZ → PLY / E57

Aplicación de escritorio para Windows que **visualiza** nubes de puntos LiDAR en formato **LAZ** o **LAS**, permite **recortar un área con una caja limitadora** y la **exporta a PLY** (binario) **o E57**. También convierte archivos completos por lotes.

![Visor con caja limitadora](assets/captura.png)

## Descarga

Descarga `ConversorLAZ.exe` desde la sección [Releases](../../releases). No requiere instalar Python ni ninguna otra dependencia.

## Visor y recorte

1. Pulsa **Abrir nube…** o arrastra un archivo `.laz` / `.las` a la ventana (o sobre el icono del `.exe`).
2. Navega la nube en 3D: arrastrar para girar, rueda para zoom, Ctrl + arrastrar (o botón central) para desplazar. Los botones **Ajustar**, **Planta** y **Perspectiva** reposicionan la cámara.
3. Ajusta la visualización:
   - **Colorear por**: color RGB, elevación, intensidad, clasificación o un color único a elección.
   - **Tamaño de punto** en píxeles y **color de fondo** (negro, gris o blanco).
   - **Máx. puntos en vista**: las nubes grandes se muestran con una muestra regular para que el visor sea fluido. La exportación siempre usa **todos** los puntos del archivo.
4. Activa **Usar caja para exportar solo el área** y ajusta los límites mín./máx. de X, Y y Z con los deslizadores o escribiendo las coordenadas. Los puntos que quedan fuera se pueden atenuar, ocultar o mostrar igual. El panel indica cuántos puntos hay dentro.
5. Elige formato (PLY, E57 o ambos) y datos a incluir, y pulsa **Exportar área de la caja…**. Sin caja, exporta la nube completa.

## Conversión por lotes

En la pestaña **Conversión por lotes** agregas varios archivos, eliges formatos y carpeta de salida, y pulsa **Convertir**. Los archivos existentes no se sobrescriben a menos que marques la opción.

## Opciones de exportación

| Opción | PLY | E57 |
|---|---|---|
| Color RGB (se convierte a 8 bits si viene en 16) | ✓ | ✓ |
| Intensidad | ✓ | ✓ |
| Clasificación | ✓ | — (el formato no la admite) |
| Coordenadas double / float | ✓ | — |
| Recentrar en el origen | ✓ (el desplazamiento queda como comentario en la cabecera) | automático |

### Precisión en E57

La librería de escritura E57 guarda las coordenadas en precisión simple. Para no perder precisión con coordenadas grandes (por ejemplo UTM), los puntos se guardan relativos al centro de la nube y ese centro se guarda en la pose del scan en doble precisión. Los visores de E57 (CloudCompare, ReCap, etc.) aplican la pose al abrir el archivo y recuperan las coordenadas originales (error < 1 mm).

### Límites

- La exportación a E57 carga en memoria los puntos exportados.
- La exportación a PLY se escribe por bloques y apenas consume memoria.
- El visor requiere una tarjeta gráfica con OpenGL 2.0 o superior.

## Ejecutar desde el código

Requiere Python 3.10 o superior.

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python conversor_laz.py
```

## Compilar el ejecutable

```powershell
.\.venv\Scripts\pip install pyinstaller
.\.venv\Scripts\pyinstaller --noconfirm --onefile --windowed --name ConversorLAZ --icon assets\icon.ico --add-data "assets;assets" --hidden-import lazrs --collect-all pye57 --collect-all lazrs conversor_laz.py
```

El ejecutable queda en `dist\ConversorLAZ.exe`.

## Versión web

`laz2ply.html` es una versión que funciona en el navegador y solo convierte a PLY (sin visor). Ábrela con Chrome o Edge. La descompresión de LAZ usa [laz-perf](https://github.com/hobuinc/laz-perf), que la página descarga desde cdn.jsdelivr.net.

## Librerías

- [laspy](https://github.com/laspy/laspy) + [lazrs](https://github.com/laz-rs/laz-rs): lectura de LAS/LAZ
- [pye57](https://github.com/davidcaron/pye57): escritura de E57
- [PySide6](https://doc.qt.io/qtforpython-6/) + [pyqtgraph](https://www.pyqtgraph.org/): interfaz y visor 3D
- [NumPy](https://numpy.org/)

La captura usa la nube de muestra *Autzen* de los datos de prueba de [PDAL](https://github.com/PDAL/PDAL).
