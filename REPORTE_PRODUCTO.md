# Reporte del producto · PUCPandas

**Producto:** aplicación web local para downscaling atmosférico en la Cordillera Blanca.
**Estado:** funcional, pero todavía en desarrollo.
**Ejecución:** local; consultar `README.md` y `docs/user-guide.md`.

## 1. Modelo y arquitectura

El producto utiliza el modelo final definido en `notebooks/PUCPandas_modelo.ipynb` y sus pesos en `models/modelo_final.pt`. Recibe datos GFS de resolución aproximada de 27 km y genera campos de 3 km sobre la rejilla WRF de la zona de estudio.

| Elemento | Detalle |
|---|---|
| Entrada | Datos GFS con cuatro variables: RH, T, U y V |
| Rejilla de entrada | 17 × 13 |
| Rejilla de salida | 70 × 35 |
| Salida | Mapas de RH, T, U y V |
| Pesos | `models/modelo_final.pt`, aproximadamente 250 MB |
| Aceleración | GPU NVIDIA con CUDA, cuando está disponible |
| Inferencia inicial | Aproximadamente 1–2 min con GPU; 5–10 min sin GPU |

El notebook contiene la lógica de preparación de datos, construcción de características, inferencia y generación de resultados. La aplicación web reutiliza ese modelo para evitar duplicar la lógica científica.

## 2. Usuario y problema

El producto está dirigido a usuarios que necesitan consultar condiciones atmosféricas de mayor detalle en la Cordillera Blanca, donde la topografía genera variaciones que no se representan adecuadamente en una rejilla global de 27 km.

Actualmente permite cargar o utilizar datos GFS preparados y obtener una predicción espacial de mayor resolución para inspección y descarga.

## 3. Propuesta de valor

PUCPandas convierte una entrada meteorológica de baja resolución en mapas atmosféricos de 3 km para la zona de estudio, centralizando en una sola interfaz la inferencia, la inspección del pipeline, los mapas y las estadísticas descriptivas.

## 4. Diferenciación

El producto no se limita a mostrar un pronóstico meteorológico general. Aplica un modelo de downscaling específico para la Cordillera Blanca y permite revisar el resultado espacial por variable, consultar sus estadísticas y descargar los valores pronosticados en CSV.

## 5. Flujo del producto

1. El usuario dispone de datos GFS con las cuatro variables requeridas.
2. Selecciona la fecha y hora o utiliza una carga de datos válida.
3. El backend ejecuta el modelo definido en `PUCPandas_modelo.ipynb` usando `modelo_final.pt`.
4. El modelo genera las cuatro variables sobre la rejilla de 70 × 35.
5. La interfaz actualiza el dashboard, el pipeline, los mapas y las estadísticas.
6. El usuario puede descargar un pronóstico diario, todos los días disponibles o un submission muestreado cada tres horas.

## 6. Estado actual y limitaciones

El producto final todavía no está completamente terminado. Actualmente la herramienta funciona cuando se le proporciona la data GFS en el formato esperado y permite ejecutar, visualizar y descargar los pronósticos.

Las principales limitaciones actuales son:

- La descarga de datos GFS todavía no está automatizada desde la aplicación.
- El usuario debe preparar o adjuntar la información de entrada.
- Las notificaciones automáticas todavía no están integradas.
- El sistema de alertas dependerá del dispositivo donde se ejecute la aplicación.

## 7. Próximos pasos

### Automatización de datos

Se integrará una tarea de backend que descargue automáticamente los datos GFS y los prepare usando la lógica de descarga ya implementada en `notebooks/PUCPandas_modelo.ipynb`. Después, el backend podrá ejecutar el modelo sin requerir una carga manual.

### Notificaciones

Se añadirá un sistema de notificaciones push para avisar al usuario cuando:

- finalice la descarga de datos;
- termine la inferencia;
- exista un nuevo pronóstico disponible;
- se produzca un error en el procesamiento.

Esta ampliación no requiere modificar la lógica principal del modelo: el trabajo restante se concentra en automatizar la adquisición de datos y conectar un servicio de notificaciones para PC o celular.

## 8. Referencias del producto

- Modelo y lógica científica: `notebooks/PUCPandas_modelo.ipynb`.
- Pesos: `models/modelo_final.pt`.
- Guía de uso: `docs/user-guide.md`.
- Guía de instalación: `README.md`.
