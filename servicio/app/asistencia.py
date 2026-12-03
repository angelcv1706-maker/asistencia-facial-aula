"""Estado de la sesión de asistencia con votación temporal.

Un estudiante se marca PRESENTE solo cuando acumula `min_detecciones` reconocimientos
aceptados (confianza ≥ umbral) en la sesión. Un único frame mal clasificado no basta para
marcar asistencia: esto reduce las falsas aceptaciones, que son el error más grave
(registrar presente a quien faltó).
"""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RegistroEstudiante:
    detecciones: int = 0
    confianza_max: float = 0.0
    primera_vez: float | None = None
    ultima_vez: float | None = None


@dataclass
class SesionAsistencia:
    sesion_clase: str
    roster: dict[str, str]                 # ID → nombre (privado)
    min_detecciones: int = 5
    inicio: float = field(default_factory=time.time)
    registros: dict[str, RegistroEstudiante] = field(default_factory=dict)
    vistos: set = field(default_factory=set)   # (frame_id, idx_rostro) para idempotencia
    rostros_desconocidos: int = 0
    frames: int = 0
    cerrada: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def registrar(self, clase: str, confianza: float, aceptado: bool, clave=None, ts=None):
        with self._lock:
            if self.cerrada:
                return
            if clave is not None:
                if clave in self.vistos:
                    return
                self.vistos.add(clave)
            if not aceptado or clase not in self.roster:
                self.rostros_desconocidos += 1
                return
            ts = ts or time.time()
            r = self.registros.setdefault(clase, RegistroEstudiante())
            r.detecciones += 1
            r.confianza_max = max(r.confianza_max, confianza)
            r.primera_vez = r.primera_vez or ts
            r.ultima_vez = ts

    def estado(self) -> dict:
        with self._lock:
            filas = []
            for id_, nombre in sorted(self.roster.items()):
                r = self.registros.get(id_, RegistroEstudiante())
                presente = r.detecciones >= self.min_detecciones
                filas.append({"id": id_, "nombre": nombre, "estado": "PRESENTE" if presente else
                              ("VERIFICANDO" if r.detecciones else "AUSENTE"),
                              "detecciones": r.detecciones, "confianza_max": round(r.confianza_max, 3),
                              "hora_llegada": time.strftime("%H:%M:%S", time.localtime(r.primera_vez))
                              if r.primera_vez else None})
            return {"sesion_clase": self.sesion_clase, "cerrada": self.cerrada, "frames": self.frames,
                    "min_detecciones": self.min_detecciones,
                    "presentes": sum(f["estado"] == "PRESENTE" for f in filas),
                    "total": len(filas), "rostros_desconocidos": self.rostros_desconocidos,
                    "estudiantes": filas}

    def exportar_csv(self, carpeta: Path) -> Path:
        carpeta.mkdir(parents=True, exist_ok=True)
        ruta = carpeta / f"asistencia_{self.sesion_clase}.csv"
        est = self.estado()
        # Excel en español usa ";" como separador de listas, y "utf-8-sig" (con BOM) hace que
        # muestre bien las tildes; así el CSV abre directamente en columnas.
        with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(est["estudiantes"][0].keys()) if est["estudiantes"] else ["id"],
                               delimiter=";")
            w.writeheader()
            w.writerows(est["estudiantes"])
        return ruta


def cargar_roster(ruta: Path, clases_modelo: list[str], clase_desc: str) -> dict[str, str]:
    """Lee data/privado/roster.csv (columnas id,nombre). Si no existe, usa los IDs como nombre."""
    roster = {c: c for c in clases_modelo if c != clase_desc}
    if ruta.exists():
        with open(ruta, encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                if fila["id"] in roster:
                    roster[fila["id"]] = fila["nombre"]
    return roster
