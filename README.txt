# Ensamble SAR — Sistema de inferencia

**Desarrollado por César Ricardo Segura Alejo**  
Proyecto UAV-SAR | Visión por computadora e inteligencia artificial

Paquete de inferencia para la detección de personas y clasificación de posturas, desarrollado como parte del proyecto UAV-SAR.

El sistema integra tres arquitecturas de visión por computadora para combinar sus predicciones mediante **Soft Voting**, aprovechando las características de cada modelo para la clasificación.

## Estructura del paquete

- `weights/`: pesos entrenados de los cuatro modelos.
- `ensemble_sar.py`: definición de arquitecturas y funciones de inferencia.
- `configuracion.json`: configuración del ensamble y definición de clases.
- `requirements.txt`: dependencias necesarias para ejecutar el sistema.

## Pipeline de inferencia

**Imagen completa → YOLO11s → Detección y recorte de persona → Clasificación mediante ensamble → Soft Voting**

El ensamble de clasificación está integrado por:

- ResNet18
- EfficientNet-B0
- ViT-B/16

Las predicciones de los tres clasificadores se combinan mediante Soft Voting, asignando el mismo peso a cada modelo.

## Clases de clasificación

| Etiqueta | Postura |
|---|---|
| 0 | De pie |
| 1 | Sentada/agachada |
| 2 | Acostada |

## Instalación y uso

1. Descomprimir el paquete.
2. Instalar las dependencias especificadas en `requirements.txt`.
3. Importar las funciones de carga e inferencia desde `ensemble_sar.py`.

### Ejemplo de uso

```python
from ensemble_sar import cargar_ensamble, predecir_ensamble

modelos, detector, transform, device = cargar_ensamble()
```

Este paquete contiene los componentes necesarios para cargar los modelos y ejecutar el pipeline de inferencia del ensamble SAR.

---

**César Ricardo Segura Alejo**  
*UAV-SAR | Sistema de percepción e inteligencia artificial*