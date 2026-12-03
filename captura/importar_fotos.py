"""Importa FOTOS de estudiantes (no videos): una carpeta por persona.

  fotos/
  ├── Juan Perez/            ← nombre de la carpeta = nombre de la persona (solo va al roster privado)
  │   ├── IMG_001.jpg        ← frontal, 3/4, perfil izquierdo, perfil derecho...
  │   └── ...
  ├── Maria Lopez/
  └── condiciones.csv        ← OPCIONAL: archivo,iluminacion,lentes,pose  (p. ej. Juan Perez/IMG_001.jpg,baja,si,)

  python -m captura.importar_fotos --origen fotos

- A cada persona se le asigna un código E01, E02... (se reutiliza si ya está en el roster).
  El nombre real solo se escribe en data/privado/roster.csv (fuera de git).
- Detecta el rostro (frontal y, si no hay, de perfil), guarda solo el recorte 160x160 y registra
  la pose detectada (frontal / tres_cuartos / perfil). Si condiciones.csv trae la pose, esa manda.
- Cada foto cuenta como una "sesión" para la partición: con 5 fotos por persona → 3 train / 1 val
  / 1 test. Las fotos sin rostro detectado se listan al final para revisarlas a mano.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2

from captura.capturar_sesion import anexar_metadata
from src.datos.rostro import crear_detector, nitidez, recortar
from src.utils import cargar_config, ruta

EXTENSIONES = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}


def leer_roster(p: Path) -> dict[str, str]:
    """nombre → id"""
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["nombre"]: r["id"] for r in csv.DictReader(f)}


def escribir_roster(p: Path, nombre_a_id: dict[str, str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "nombre"])
        for nombre, id_ in sorted(nombre_a_id.items(), key=lambda kv: kv[1]):
            w.writerow([id_, nombre])


def leer_condiciones(origen: Path) -> dict[str, dict]:
    p = origen / "condiciones.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["archivo"].replace("\\", "/"): r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", required=True, help="Carpeta con una subcarpeta por persona")
    ap.add_argument("--iluminacion", default="alta", help="Valor por defecto si no hay condiciones.csv")
    ap.add_argument("--lentes", default="no")
    ap.add_argument("--distancia", default="cerca")
    args = ap.parse_args()

    cfg = cargar_config()
    origen = Path(args.origen)
    raiz = ruta(cfg["rutas"]["raw"])
    p_roster = ruta(cfg["rutas"]["roster"])
    roster = leer_roster(p_roster)
    cond = leer_condiciones(origen)
    detector = crear_detector(cfg)
    margen, tam = cfg["deteccion"]["margen"], cfg["captura"]["tamano_recorte"]

    personas = sorted(d for d in origen.iterdir() if d.is_dir())
    siguiente = max([int(i[1:]) for i in roster.values()] + [0]) + 1
    filas, sin_rostro, resumen = [], [], []
    for persona in personas:
        nombre = persona.name.strip()
        if nombre not in roster:
            roster[nombre] = f"E{siguiente:02d}"
            siguiente += 1
        id_ = roster[nombre]
        destino = raiz / id_
        ya = len(list(destino.rglob("*.jpg"))) if destino.exists() else 0
        fotos = sorted(f for f in persona.iterdir() if f.suffix.lower() in EXTENSIONES)
        n_ok = 0
        for k, foto in enumerate(fotos, start=ya + 1):
            img = cv2.imread(str(foto))  # aplica la orientación EXIF de las fotos del celular
            if img is None:
                sin_rostro.append(f"{nombre}/{foto.name} (no se pudo leer; HEIC → conviértala a JPG)")
                continue
            cajas = detector.detectar(img, permitir_perfil=True)
            if not cajas:
                sin_rostro.append(f"{nombre}/{foto.name}")
                continue
            pose_det = detector.ultima_pose or "na"
            c = cond.get(f"{persona.name}/{foto.name}", {})
            rec = recortar(img, cajas[0], margen, tam)
            id_ses = f"{id_}_F{k:02d}"
            archivo = destino / id_ses / "f000.jpg"
            archivo.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(archivo), rec, [cv2.IMWRITE_JPEG_QUALITY, 95])
            filas.append(dict(ruta=archivo.relative_to(raiz).as_posix(), clase=id_, id_sesion=id_ses,
                              sesion=k, iluminacion=c.get("iluminacion") or args.iluminacion,
                              lentes=c.get("lentes") or args.lentes, distancia=args.distancia,
                              pose=c.get("pose") or pose_det, nitidez=round(nitidez(rec), 1),
                              timestamp=datetime.now().isoformat(timespec="seconds"), origen="foto"))
            n_ok += 1
        resumen.append((id_, len(fotos), n_ok))

    anexar_metadata(ruta(cfg["rutas"]["metadata"]), filas)
    escribir_roster(p_roster, roster)
    print(f"{'ID':<5} {'fotos':>5} {'rostros':>8}")
    for id_, n, ok in resumen:
        aviso = "  ← menos de 3: no alcanza para train/val/test" if ok < 3 else ""
        print(f"{id_:<5} {n:>5} {ok:>8}{aviso}")
    print(f"\n{len(filas)} recortes guardados. Roster privado en {p_roster}")
    if sin_rostro:
        print("\nSin rostro detectado (revíselas o recórtelas a mano):")
        for s in sin_rostro:
            print("  -", s)


if __name__ == "__main__":
    main()
