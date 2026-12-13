# Conversor LAZ → PLY / E57

Aplicación de escritorio para Windows que convierte nubes de puntos LiDAR en formato **LAZ** o **LAS** a **PLY** (binario) y **E57**.

## Descarga

Descarga `ConversorLAZ.exe` desde la sección [Releases](../../releases). No requiere instalar Python ni ninguna otra dependencia.

## Uso

1. Abre `ConversorLAZ.exe` (o arrastra archivos `.laz` / `.las` sobre el icono).
2. Agrega uno o varios archivos con **Agregar archivos…**.
3. Elige el formato de salida: PLY, E57 o ambos.
4. Ajusta las opciones y pulsa **Convertir**.

### Opciones

| Opción | PLY | E57 |
|---|---|---|
| Color RGB (se convierte a 8 bits si viene en 16) | ✓ | ✓ |
| Intensidad | ✓ | ✓ |
| Clasificación | ✓ | — (el formato no la admite) |
| Coordenadas double / float | ✓ | — |
| Recentrar en el origen | ✓ (el desplazamiento queda como comentario en la cabecera) | automático |

Los archivos se guardan en la misma carpeta que el original o en la carpeta que elijas. Los archivos existentes no se sobrescriben a menos que marques la opción.

### Precisión en E57

La librería de escritura E57 guarda las coordenadas en precisión simple. Para no perder precisión con coordenadas grandes (por ejemplo UTM), los puntos se guardan relativos al centro de la nube y ese centro se guarda en la pose del scan en doble precisión. Los visores de E57 (CloudCompare, ReCap, etc.) aplican la pose al abrir el archivo y recuperan las coordenadas originales (error < 1 mm).

### Límites

- La exportación a E57 carga la nube completa en memoria.
- La exportación a PLY se escribe por bloques y apenas consume memoria.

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
.\.venv\Scripts\pyinstaller --noconfirm --onefile --windowed --name ConversorLAZ --hidden-import lazrs --collect-all pye57 --collect-all lazrs conversor_laz.py
```

El ejecutable queda en `dist\ConversorLAZ.exe`.

## Versión web

`laz2ply.html` es una versión que funciona en el navegador y solo convierte a PLY. Ábrela con Chrome o Edge. La descompresión de LAZ usa [laz-perf](https://github.com/hobuinc/laz-perf), que la página descarga desde cdn.jsdelivr.net.

## Librerías

- [laspy](https://github.com/laspy/laspy) + [lazrs](https://github.com/laz-rs/laz-rs): lectura de LAS/LAZ
- [pye57](https://github.com/davidcaron/pye57): escritura de E57
- [NumPy](https://numpy.org/)
