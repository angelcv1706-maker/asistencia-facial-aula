"""Entrenamiento de la red profunda para una representación de entrada (Ruta B).

  python -m src.entrenar --representacion imagen --semilla 42
  python -m src.entrenar --representacion fft    --semilla 42
  python -m src.entrenar --representacion lbp    --semilla 42

- Optimizador AdamW, lr 1e-3 con decaimiento coseno, weight decay 1e-4.
- CrossEntropyLoss con pesos inversos a la frecuencia de clase (DESCONOCIDO suele tener más
  o menos imágenes que cada estudiante).
- Early stopping sobre el F1 macro de VALIDACIÓN; el conjunto de prueba no se toca aquí.
- Al final se calibra en validación el umbral de confianza para rechazo de desconocidos.
- Todo se registra en MLflow (parámetros, métricas por época, artefactos y modelo).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datos.dataset import DatasetRostros, cargar_particion
from src.metricas import calibrar_umbral, figura_curvas, metricas
from src.modelos.redes import construir_modelo, modo_entrenamiento
from src.utils import (cargar_config, configurar_mlflow, fijar_semilla, guardar_json, hash_commit,
                       ruta)


def _init_worker(wid):
    import random

    semilla = torch.initial_seed() % 2**32
    np.random.seed(semilla)
    random.seed(semilla)


def crear_loader(ds, batch, workers, barajar, semilla):
    g = torch.Generator()
    g.manual_seed(semilla)
    return DataLoader(ds, batch_size=batch, shuffle=barajar, num_workers=workers,
                      worker_init_fn=_init_worker, generator=g, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)


@torch.no_grad()
def inferir(modelo, loader, dispositivo, criterio=None):
    modelo.eval()
    probs, ys, perdida, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(dispositivo), y.to(dispositivo)
        logits = modelo(x)
        if criterio is not None:
            perdida += criterio(logits, y).item() * len(y)
            n += len(y)
        probs.append(torch.softmax(logits, 1).cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs), (perdida / max(1, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--representacion", default="imagen", choices=["imagen", "fft", "lbp", "wavelet"])
    ap.add_argument("--arquitectura", default=None)
    ap.add_argument("--semilla", type=int, default=None)
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--sin-preentrenado", action="store_true")
    ap.add_argument("--integrante", default="equipo", help="Quién ejecuta (tag de MLflow)")
    args = ap.parse_args()

    cfg = cargar_config()
    ent = cfg["entrenamiento"]
    semilla = args.semilla if args.semilla is not None else cfg["semilla"]
    arq = args.arquitectura or ent["arquitectura"]
    epocas = args.epocas or ent["epocas"]
    lr = args.lr or ent["lr"]
    batch = args.batch or ent["batch"]
    workers = ent["num_workers"] if args.num_workers is None else args.num_workers
    preentrenado = ent["preentrenado"] and not args.sin_preentrenado
    fijar_semilla(semilla)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, clases = cargar_particion(cfg)
    desc = cfg["clase_desconocido"]
    idx_desc = clases.index(desc) if desc in clases else None
    tr, va = df[df.split == "train"], df[df.split == "val"]
    ds_tr = DatasetRostros(tr, clases, args.representacion, cfg, entrenamiento=True)
    ds_va = DatasetRostros(va, clases, args.representacion, cfg, entrenamiento=False)
    dl_tr = crear_loader(ds_tr, batch, workers, True, semilla)
    dl_va = crear_loader(ds_va, batch, workers, False, semilla)

    conteo = tr["clase"].value_counts().reindex(clases).fillna(0).to_numpy()
    pesos = torch.tensor(conteo.sum() / (len(clases) * np.maximum(conteo, 1)), dtype=torch.float32)
    criterio = nn.CrossEntropyLoss(weight=pesos.to(dispositivo))

    modelo = construir_modelo(arq, len(clases), preentrenado).to(dispositivo)
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(entrenables, lr=lr, weight_decay=ent["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas)

    nombre_run = f"{arq}-{args.representacion}-s{semilla}"
    dir_salida = ruta(cfg["rutas"]["modelos"]) / nombre_run
    dir_salida.mkdir(parents=True, exist_ok=True)
    mlflow = configurar_mlflow(cfg)

    with mlflow.start_run(run_name=nombre_run) as run:
        mlflow.set_tags({"tipo": "profundo", "representacion": args.representacion,
                         "arquitectura": arq, "commit": hash_commit(), "integrante": args.integrante})
        mlflow.log_params({"arquitectura": arq, "representacion": args.representacion, "lr": lr,
                           "batch": batch, "epocas_max": epocas, "optimizador": "AdamW",
                           "weight_decay": ent["weight_decay"], "paciencia": ent["paciencia"],
                           "semilla": semilla, "preentrenado": preentrenado,
                           "n_clases": len(clases), "n_train": len(tr), "n_val": len(va),
                           "tamano": cfg["imagen"]["tamano"], "dispositivo": str(dispositivo),
                           "n_parametros": sum(p.numel() for p in modelo.parameters()),
                           "n_entrenables": sum(p.numel() for p in entrenables)})

        mejor_f1, mejor_ep, sin_mejora, historial = -1.0, 0, 0, []
        for ep in range(1, epocas + 1):
            modo_entrenamiento(modelo)
            t0 = time.perf_counter()
            t_datos = t_comp = 0.0
            perd, ys, preds = 0.0, [], []
            t_ini = time.perf_counter()
            for x, y in dl_tr:
                t1 = time.perf_counter()
                t_datos += t1 - t_ini
                x, y = x.to(dispositivo), y.to(dispositivo)
                opt.zero_grad()
                logits = modelo(x)
                loss = criterio(logits, y)
                loss.backward()
                opt.step()
                if dispositivo.type == "cuda":
                    torch.cuda.synchronize()
                perd += loss.item() * len(y)
                ys.append(y.cpu().numpy())
                preds.append(logits.argmax(1).cpu().numpy())
                t_ini = time.perf_counter()
                t_comp += t_ini - t1
            sched.step()
            ys, preds = np.concatenate(ys), np.concatenate(preds)
            m_tr = metricas(ys, preds)
            yv, pv, loss_v = inferir(modelo, dl_va, dispositivo, criterio)
            m_va = metricas(yv, pv.argmax(1), idx_desc)
            h = {"epoca": ep, "train_loss": perd / len(ys), "train_f1_macro": m_tr["f1_macro"],
                 "val_loss": loss_v, "val_f1_macro": m_va["f1_macro"], "val_acc": m_va["acc"],
                 "lr": sched.get_last_lr()[0], "t_epoca_s": time.perf_counter() - t0,
                 "t_datos_s": t_datos, "t_computo_s": t_comp}
            historial.append(h)
            mlflow.log_metrics({k: v for k, v in h.items() if k != "epoca"}, step=ep)
            print(f"ep {ep:02d} | loss {h['train_loss']:.3f}/{loss_v:.3f} | F1 tr {m_tr['f1_macro']:.3f} "
                  f"val {m_va['f1_macro']:.3f} | {h['t_epoca_s']:.1f}s (datos {t_datos:.1f}s)")
            if m_va["f1_macro"] > mejor_f1:
                mejor_f1, mejor_ep, sin_mejora = m_va["f1_macro"], ep, 0
                torch.save(modelo.state_dict(), dir_salida / "modelo.pth")
            else:
                sin_mejora += 1
                if sin_mejora >= ent["paciencia"]:
                    print(f"Early stopping en época {ep} (mejor: {mejor_ep})")
                    break

        # Modelo final = mejor época en validación. Calibración del umbral en validación.
        modelo.load_state_dict(torch.load(dir_salida / "modelo.pth", map_location=dispositivo))
        yv, pv, _ = inferir(modelo, dl_va, dispositivo)
        umbral = calibrar_umbral(yv, pv, idx_desc)
        from src.metricas import aplicar_umbral

        m_final = metricas(yv, aplicar_umbral(pv, umbral, idx_desc), idx_desc)
        meta = {"clases": clases, "clase_desconocido": desc, "representacion": args.representacion,
                "arquitectura": arq, "umbral": umbral, "imagen": cfg["imagen"],
                "semilla": semilla, "mejor_epoca": mejor_ep, "run_id": run.info.run_id}
        guardar_json(meta, dir_salida / "metadata.json")
        guardar_json(historial, dir_salida / "historial.json")
        figura_curvas(historial, dir_salida / "curvas.png")

        mlflow.log_metrics({"mejor_epoca": mejor_ep, "umbral": umbral,
                            **{f"val_final_{k}": v for k, v in m_final.items()},
                            "t_epoca_medio_s": float(np.mean([h["t_epoca_s"] for h in historial])),
                            "frac_tiempo_datos": float(np.sum([h["t_datos_s"] for h in historial]) /
                                                       np.sum([h["t_epoca_s"] for h in historial]))})
        mlflow.log_artifacts(str(dir_salida), artifact_path="modelo_final")
        print(f"\nMejor época {mejor_ep} | val F1 macro {mejor_f1:.4f} | umbral {umbral:.2f}")
        print(f"Validación con umbral: {m_final}")
        print(f"Artefactos en {dir_salida} | run_id {run.info.run_id}")


if __name__ == "__main__":
    main()
