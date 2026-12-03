# Consentimiento informado para la captura de imágenes faciales con fines académicos

**Proyecto:** Sistema de control de asistencia en aula mediante reconocimiento facial
**Curso:** Percepción Computacional (ISIA-111), Universidad Privada Antenor Orrego, semestre 2026-20
**Docente:** Caballero Alvarado, Armando Javier
**Responsables del tratamiento:** integrantes del Grupo N.° ___ (nombres al pie)

## 1. Qué se recogerá
Clips de video de 8 a 10 segundos de su rostro (unos 13 clips), grabados con cámara web o celular
en el aula, con luz alta y baja, con y sin lentes, y a 1 m y 3 m de distancia. De cada clip se
guardan solo **recortes del rostro** (unos 20 por clip). Los clips originales se eliminan después de
extraer los recortes.

Su rostro es un **dato biométrico** y, por tanto, un **dato sensible** según el art. 2.5 de la
Ley N.° 29733, Ley de Protección de Datos Personales. Su tratamiento exige consentimiento expreso
y por escrito, que es el que se solicita en este documento.

## 2. Para qué se usará
Solo para entrenar y evaluar un modelo académico de reconocimiento facial que marca asistencia
**dentro del curso**. **No** se usará para controlar la asistencia oficial, para fines comerciales
ni para inferir características como el origen étnico, la edad o el estado de ánimo.

## 3. Cómo se protegerá
- **Seudonimización:** a cada participante se le asigna un código (E01, E02…). Los archivos,
  el modelo y los resultados usan solo ese código. La tabla código↔nombre se guarda en un archivo
  aparte, fuera del repositorio, y solo la consultan los integrantes del grupo.
- **Almacenamiento:** un disco local cifrado de un integrante, más una copia temporal en Google
  Colab para el entrenamiento, que se borra al terminar cada sesión. Las imágenes **no** se suben a
  GitHub ni a ningún servicio público.
- **Informe y video:** las figuras con rostros se pixelan, salvo que usted marque la casilla de abajo.
- **Sistema en vivo:** durante la demostración, la cámara no guarda imágenes; solo registra la lista
  de asistencia (código, hora y confianza).

## 4. Plazo de conservación
Las imágenes y los modelos entrenados se eliminarán a más tardar el **___ / ___ / 2026**, al
cierre del semestre. Solo se conservarán métricas agregadas que no permiten identificar a nadie.

## 5. Sus derechos
La participación es **voluntaria**. Negarse no afecta su nota ni su relación con el curso.
Puede **retirar su consentimiento** en cualquier momento escribiendo a ______________; en ese caso
se borrarán sus imágenes y se reentrenará el modelo sin ellas. Puede ejercer sus derechos de
acceso, rectificación, cancelación y oposición conforme a la Ley N.° 29733 y su Reglamento
(D.S. N.° 016-2024-JUS).

## 6. Autorización

- [ ] Autorizo la captura y el uso de imágenes de mi rostro en los términos descritos.
- [ ] Autorizo que mi rostro aparezca **sin pixelar** en el informe y el video del curso (opcional).

| Nombre completo | Código asignado | Firma | Fecha |
|---|---|---|---|
| | E__ | | |

Firmas de los responsables del grupo: ____________________________________________
