"""Identificación abierta 1:N con galería de estudiantes (plan A).

Regla de decisión (igual para TODAS las representaciones, para que la comparación sea justa):
  vector del rostro → similitud coseno con la galería de cada estudiante (centroide o vecino más
  cercano) → si la similitud máxima ≥ τ, se acepta como ese estudiante; si no, DESCONOCIDO.

Protocolo (sin tocar la prueba hasta el final):
  - τ se calibra con identidades externas de VALIDACIÓN para que acepten ≤ FAR objetivo (1 %).
  - DIR de validación: leave-one-out sobre las fotos de registro de cada estudiante (se saca una
    foto, se registra con las demás y se consulta con la que salió).
  - Prueba sellada: 1 foto por estudiante que nunca se usó + identidades externas nunca vistas.

Métricas: DIR (consultas de estudiantes aceptadas Y asignadas a la persona correcta), FAR
(desconocidos aceptados), falso rechazo separado en rechazo y confusión, rank-1 cerrado. IC95 por
bootstrap REMUESTREANDO PERSONAS (no fotos), porque las fotos de una persona no son independientes.

Comandos:
  python -m src.galeria comparar                          # tabla Ruta B en validación + selección
  python -m src.galeria evaluar --confirmar-prueba        # baseline vs sistema en prueba (una vez)
  python -m src.galeria frecuencias                       # bandas discriminantes y ablación espectral
"""
from __future__ import annotations

import argparse
import hashlib
import time
from datetime import datetime

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metricas import figura_confusion
from src.modelos.extractores import Vectorizador, es_clasica, vectores_crudos_dataset
from src.utils import (cargar_config, configurar_mlflow, guardar_json, hash_commit, leer_json, ruta)


# ============================== galería y decisión ==============================

from src.modelos.galeria_base import Galeria, calibrar_tau, decidir  # noqa: E402,F401


# ============================== métricas ==============================

def metricas(r: pd.DataFrame, desc: str) -> dict:
    reg = r.verdad != desc
    acierto = r.aceptado & (r.top1 == r.verdad)
    out = {"dir": acierto[reg].mean(), "frr_rechazo": (~r.aceptado[reg]).mean(),
           "frr_confusion": (r.aceptado & (r.top1 != r.verdad))[reg].mean(),
           "rank1": (r.top1 == r.verdad)[reg].mean(), "far": r.aceptado[~reg].mean(),
           "n_registradas": int(reg.sum()), "n_desconocidas": int((~reg).sum()),
           "personas_registradas": int(r.grupo[reg].nunique()),
           "personas_desconocidas": int(r.grupo[~reg].nunique())}
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def _sumas_por_grupo(r: pd.DataFrame, desc: str, col: str):
    reg = r[r.verdad != desc]
    unk = r[r.verdad == desc]
    a = reg.groupby("grupo").agg(ok=(col, "sum"), n=(col, "size"))
    b = unk.groupby("grupo").agg(ok=("aceptado", "sum"), n=("aceptado", "size"))
    return a, b


def bootstrap(r: pd.DataFrame, desc: str, B: int = 1000, semilla: int = 42, r_base: pd.DataFrame | None = None):
    """IC95 percentil del DIR y del FAR remuestreando PERSONAS. Si se da r_base (mismas consultas,
    otro modelo), devuelve también el IC95 pareado de la diferencia de DIR."""
    rng = np.random.default_rng(semilla)
    r = r.assign(ok=r.aceptado & (r.top1 == r.verdad))
    a, b = _sumas_por_grupo(r, desc, "ok")
    if r_base is not None:
        rb = r_base.assign(ok=r_base.aceptado & (r_base.top1 == r_base.verdad))
        ab, _ = _sumas_por_grupo(rb, desc, "ok")
        ab = ab.reindex(a.index)
    dirs, fars, difs = [], [], []
    for _ in range(B):
        ia = rng.integers(0, len(a), len(a))
        sa = a.iloc[ia]
        dirs.append(sa.ok.sum() / sa.n.sum())
        if len(b):
            sb = b.iloc[rng.integers(0, len(b), len(b))]
            fars.append(sb.ok.sum() / sb.n.sum())
        if r_base is not None:
            difs.append(dirs[-1] - ab.iloc[ia].ok.sum() / ab.iloc[ia].n.sum())
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
    out = {"dir_ic95": q(dirs), "far_ic95": q(fars)}
    if r_base is not None:
        out["dif_dir_ic95"] = q(difs)
    return out


# ============================== datos ==============================

def cargar_datos(cfg):
    df = pd.read_csv(ruta(cfg["rutas"]["particion"]))
    desc = cfg["clase_desconocido"]
    df["grupo"] = np.where(df.clase == desc, df.id_sesion, df.clase)
    return df, desc


def preparar_vectores(cfg, df: pd.DataFrame, rep: str, incluir_prueba: bool):
    """Vectores normalizados de las filas necesarias. Ajusta la proyección (clásicas) SOLO con train."""
    usar = df.split.isin(["train", "val"] + (["test"] if incluir_prueba else []))
    raiz = ruta(cfg["rutas"]["raw"])
    X_raw = np.full((len(df), 1), np.nan, np.float32)
    idx = np.where(usar)[0]
    crudos = vectores_crudos_dataset(df.ruta.iloc[idx].tolist(), rep, raiz, cfg["imagen"],
                                     cache=ruta("data/cache/vectores"))
    X_raw = np.zeros((len(df), crudos.shape[1]), np.float32)
    X_raw[idx] = crudos
    vec = Vectorizador(rep, cfg["imagen"]).ajustar(X_raw[(df.split == "train").to_numpy()], cfg["semilla"])
    X = vec.transformar(X_raw)
    X[~usar.to_numpy()] = np.nan
    return X, vec


def validar(X, df, desc, agregacion, far):
    """τ con desconocidos de validación + DIR por leave-one-out sobre el registro de estudiantes."""
    est = ((df.clase != desc) & (df.split == "train")).to_numpy()
    unk = ((df.clase == desc) & (df.split == "val")).to_numpy()
    G = Galeria(X[est], df.clase[est], agregacion)
    S_unk = G.puntuar(X[unk])
    tau = calibrar_tau(S_unk.max(1), far)
    filas_est = df[est].reset_index(drop=True)
    cuenta = filas_est.clase.value_counts()
    S_loo, keep = [], []
    for i in range(len(filas_est)):
        if cuenta[filas_est.clase[i]] < 2:
            continue
        S_loo.append(G.puntuar_dejando_fuera(i))
        keep.append(i)
    S = np.vstack([np.array(S_loo).reshape(-1, len(G.clases)), S_unk])
    consultas = pd.concat([filas_est.iloc[keep], df[unk]], ignore_index=True)
    pred, top1, sim, acept = decidir(S, G.clases, tau, desc)
    r = consultas.assign(verdad=np.where(consultas.clase == desc, desc, consultas.clase),
                         pred=pred, top1=top1, sim=sim, aceptado=acept)
    return r, tau, G


def probar(X, df, desc, agregacion, tau):
    est = ((df.clase != desc) & (df.split == "train")).to_numpy()
    q = (df.split == "test").to_numpy()
    G = Galeria(X[est], df.clase[est], agregacion)
    pred, top1, sim, acept = decidir(G.puntuar(X[q]), G.clases, tau, desc)
    c = df[q].reset_index(drop=True)
    return c.assign(verdad=np.where(c.clase == desc, desc, c.clase), pred=pred, top1=top1,
                    sim=sim, aceptado=acept), G


def ms_por_rostro(rep, cfg, df, n=30):
    raiz = ruta(cfg["rutas"]["raw"])
    rostros = [cv2.imread(str(raiz / p)) for p in df.ruta.iloc[:n]]
    v = Vectorizador(rep, cfg["imagen"])
    v.crudos(rostros[:2])  # calentamiento (carga de la red)
    t0 = time.perf_counter()
    for r in rostros:
        v.crudos([r])
    return (time.perf_counter() - t0) / len(rostros) * 1000


def fmt_ic(v, ic):
    return f"{v:.3f} ({ic[0]:.3f}–{ic[1]:.3f})"


def desagregar(r: pd.DataFrame, desc: str, ejes=("pose", "iluminacion", "lentes")):
    reg = r[r.verdad != desc]
    filas = []
    for eje in [e for e in ejes if e in reg.columns]:
        for valor, g in reg.groupby(eje):
            ok = g.aceptado & (g.top1 == g.verdad)
            filas.append({"eje": eje, "condicion": valor, "consultas": len(g), "personas": g.grupo.nunique(),
                          "DIR": round(ok.mean(), 3), "rechazos": int((~g.aceptado).sum()),
                          "confusiones": int((g.aceptado & (g.top1 != g.verdad)).sum()),
                          "sim_media": round(g.sim.mean(), 3)})
    return pd.DataFrame(filas)


# ============================== comandos ==============================

def cmd_comparar(args, cfg):
    df, desc = cargar_datos(cfg)
    g = cfg["galeria"]
    reps = args.representaciones or g["representaciones"]
    mlflow = configurar_mlflow(cfg)
    filas, resultados = [], {}
    for rep in reps:
        t0 = time.perf_counter()
        try:
            X, vec = preparar_vectores(cfg, df, rep, incluir_prueba=False)
        except Exception as e:  # p. ej. pesos no descargables
            print(f"[{rep}] OMITIDA: {e}")
            continue
        r, tau, G = validar(X, df, desc, g["agregacion"], g["far_objetivo"])
        m = metricas(r, desc)
        ci = bootstrap(r, desc, g["bootstrap"], cfg["semilla"])
        ms = ms_por_rostro(rep, cfg, df)
        dim = vec.dimension or X.shape[1]
        resultados[rep] = (m, tau)
        filas.append({"representacion": rep, "tipo": "clásica" if es_clasica(rep) else "red preentrenada",
                      "dimension": dim, "DIR_val": m["dir"], "DIR_IC95": ci["dir_ic95"], "FAR_val": m["far"],
                      "rank1": m["rank1"], "rechazo": m["frr_rechazo"], "confusion": m["frr_confusion"],
                      "tau": tau, "ms_por_rostro": ms})
        print(f"[{rep:<22}] DIR {fmt_ic(m['dir'], ci['dir_ic95'])} | FAR {m['far']:.3f} | rank-1 {m['rank1']:.3f} "
              f"| τ {tau:.3f} | {ms:.1f} ms | {time.perf_counter() - t0:.0f} s")
        with mlflow.start_run(run_name=f"rutaB-{rep}"):
            mlflow.set_tags({"tipo": "ruta_b", "representacion": rep, "commit": hash_commit(),
                             "familia": "clasica" if es_clasica(rep) else rep.split(":")[0],
                             "integrante": args.integrante})
            mlflow.log_params({"representacion": rep, "agregacion": g["agregacion"], "dimension": dim,
                               "far_objetivo": g["far_objetivo"], "semilla": cfg["semilla"],
                               "protocolo_val": "leave-one-out registro + desconocidos val",
                               "n_consultas_reg": m["n_registradas"], "n_consultas_desc": m["n_desconocidas"]})
            mlflow.log_metrics({"val_dir": m["dir"], "val_far": m["far"], "val_rank1": m["rank1"],
                                "val_frr_rechazo": m["frr_rechazo"], "val_frr_confusion": m["frr_confusion"],
                                "val_dir_ic_inf": ci["dir_ic95"][0], "val_dir_ic_sup": ci["dir_ic95"][1],
                                "umbral": tau, "ms_por_rostro": ms})
    tabla = pd.DataFrame(filas)
    if tabla.empty:
        raise SystemExit("Ninguna representación pudo calcularse")

    # Regla de selección (fijada antes de ver resultados): mayor DIR de validación; si varias quedan
    # a menos de la tolerancia del mejor, la más simple según el orden de cfg.galeria.representaciones.
    orden = {r: i for i, r in enumerate(g["representaciones"])}
    mejor = tabla.DIR_val.max()
    cand = tabla[tabla.DIR_val >= mejor - g["tolerancia_seleccion"]].copy()
    cand["orden"] = cand.representacion.map(lambda r: orden.get(r, 999))
    elegida = cand.sort_values("orden").iloc[0].representacion

    # Agregación de la galería para la representación elegida: centroide (más simple) vs vecino más cercano
    X, _ = preparar_vectores(cfg, df, elegida, incluir_prueba=False)
    agreg = {}
    for a in ("centroide", "max"):
        r_a, tau_a, _ = validar(X, df, desc, a, g["far_objetivo"])
        agreg[a] = (metricas(r_a, desc)["dir"], tau_a, r_a)
    agregacion = "max" if agreg["max"][0] > agreg["centroide"][0] + g["tolerancia_seleccion"] else "centroide"
    r_sel, tau_sel = agreg[agregacion][2], agreg[agregacion][1]

    out = ruta(cfg["rutas"]["figuras"])
    out.mkdir(exist_ok=True)
    tabla_md = tabla.assign(
        DIR_val=[fmt_ic(d, ic) for d, ic in zip(tabla.DIR_val, tabla.DIR_IC95)]).drop(columns="DIR_IC95")
    tabla.to_csv(out / "tabla_ruta_b.csv", index=False)
    (out / "tabla_ruta_b.md").write_text(tabla_md.round(3).to_markdown(index=False), encoding="utf-8")
    desagregar(r_sel, desc).to_csv(out / "desagregado_val_loo.csv", index=False)
    figura_ruta_b(tabla, elegida, out / "ruta_b_val.png")

    seleccion = {"representacion": elegida, "agregacion": agregacion, "tau_val": tau_sel,
                 "dir_val": agreg[agregacion][0], "dir_val_centroide": agreg["centroide"][0],
                 "dir_val_max": agreg["max"][0], "baseline": g["baseline"],
                 "far_objetivo": g["far_objetivo"],
                 "particion_md5": hashlib.md5(ruta(cfg["rutas"]["particion"]).read_bytes()).hexdigest(),
                 "fecha": datetime.now().isoformat(timespec="seconds"),
                 "regla": "max DIR val; empate (< tolerancia) → la más simple"}
    guardar_json(seleccion, ruta(cfg["rutas"]["modelos"]) / "seleccion.json")
    print("\n" + tabla_md.round(3).to_string(index=False))
    print(f"\nSeleccionada: {elegida} · agregación {agregacion} "
          f"(centroide {agreg['centroide'][0]:.3f} vs max {agreg['max'][0]:.3f}) · τ {tau_sel:.4f}")
    print(f"Preregistro guardado en models/seleccion.json. La prueba sigue sellada.")


def figura_ruta_b(tabla, elegida, archivo):
    t = tabla.sort_values("DIR_val")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.2))
    lo = [d - ic[0] for d, ic in zip(t.DIR_val, t.DIR_IC95)]
    hi = [ic[1] - d for d, ic in zip(t.DIR_val, t.DIR_IC95)]
    colores = ["#2563eb" if r == elegida else ("#9ca3af" if c == "clásica" else "#60a5fa")
               for r, c in zip(t.representacion, t.tipo)]
    ax.barh(t.representacion, t.DIR_val, xerr=[lo, hi], color=colores, capsize=3)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("DIR en validación (leave-one-out), τ a FAR 1 % — barras: IC95 por persona")
    ax.set_title("Ruta B: misma regla de galería, distintas representaciones")
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def cmd_evaluar(args, cfg):
    if not args.confirmar_prueba:
        raise SystemExit("La prueba está sellada. Use --confirmar-prueba solo para la evaluación final.")
    sello = ruta(cfg["rutas"]["modelos"]) / "prueba_evaluada.json"
    if sello.exists() and not args.forzar:
        raise SystemExit(f"La prueba ya se evaluó ({leer_json(sello)['fecha']}). Repetirla anula su valor; "
                         "si hubo un error técnico, use --forzar y decláralo en el informe.")
    sel = leer_json(ruta(cfg["rutas"]["modelos"]) / "seleccion.json")
    df, desc = cargar_datos(cfg)
    g = cfg["galeria"]
    out = ruta(cfg["rutas"]["figuras"])
    mlflow = configurar_mlflow(cfg)
    res = {}
    modelos = [("baseline", sel["baseline"], "centroide"), ("sistema", sel["representacion"], sel["agregacion"])]
    for nombre, rep, agreg in modelos:
        X, vec = preparar_vectores(cfg, df, rep, incluir_prueba=True)
        _, tau, _ = validar(X, df, desc, agreg, g["far_objetivo"])  # τ de validación, fijo en prueba
        r, G = probar(X, df, desc, agreg, tau)
        res[nombre] = dict(rep=rep, agreg=agreg, tau=tau, r=r, X=X, vec=vec, G=G, m=metricas(r, desc))
    for nombre in res:
        ci = bootstrap(res[nombre]["r"], desc, g["bootstrap"], cfg["semilla"],
                       r_base=res["baseline"]["r"] if nombre == "sistema" else None)
        res[nombre]["ci"] = ci

    s, b = res["sistema"], res["baseline"]
    clases = s["G"].clases + [desc]
    idx = {c: i for i, c in enumerate(clases)}
    for nombre in res:
        rr = res[nombre]["r"]
        figura_confusion(rr.verdad.map(idx).to_numpy(), rr.pred.map(idx).to_numpy(), clases,
                         out / f"confusion_prueba_{nombre}.png",
                         f"{res[nombre]['rep']} — prueba (τ de validación)")
    desagregar(s["r"], desc).to_csv(out / "desagregado_prueba.csv", index=False)
    figura_dir_far(res, desc, out / "dir_far_prueba.png", g["far_objetivo"])
    mosaico_errores(s["r"], desc, ruta(cfg["rutas"]["raw"]), out / "errores_prueba.png", args.anonimizar)
    ms = ms_por_rostro(s["rep"], cfg, df)

    resumen = {}
    for nombre in res:
        m, ci = res[nombre]["m"], res[nombre]["ci"]
        resumen[nombre] = {"representacion": res[nombre]["rep"], "agregacion": res[nombre]["agreg"],
                           "tau": res[nombre]["tau"], **m, **{k: list(v) for k, v in ci.items()}}
        with mlflow.start_run(run_name=f"prueba-{nombre}-{res[nombre]['rep']}") as run:
            mlflow.set_tags({"tipo": nombre, "representacion": res[nombre]["rep"], "commit": hash_commit(),
                             "test_evaluado": "si", "integrante": args.integrante})
            mlflow.log_params({"representacion": res[nombre]["rep"], "agregacion": res[nombre]["agreg"],
                               "far_objetivo": g["far_objetivo"], "semilla": cfg["semilla"]})
            mlflow.log_metrics({"umbral": res[nombre]["tau"], "test_dir": m["dir"], "test_far": m["far"],
                                "test_rank1": m["rank1"], "test_frr_rechazo": m["frr_rechazo"],
                                "test_frr_confusion": m["frr_confusion"],
                                "test_dir_ic_inf": ci["dir_ic95"][0], "test_dir_ic_sup": ci["dir_ic95"][1],
                                "test_far_ic_inf": ci["far_ic95"][0], "test_far_ic_sup": ci["far_ic95"][1]})
            if nombre == "sistema":
                mlflow.log_metric("ms_por_rostro", ms)
                mlflow.log_metrics({"dif_dir_vs_baseline_ic_inf": ci["dif_dir_ic95"][0],
                                    "dif_dir_vs_baseline_ic_sup": ci["dif_dir_ic95"][1]})
                destino = construir_artefacto(cfg, df, desc, s, run.info.run_id)
                mlflow.log_artifacts(str(destino), artifact_path="modelo_final")
                resumen[nombre]["run_id"] = run.info.run_id
            for f in out.glob("*prueba*"):
                mlflow.log_artifact(str(f), artifact_path="figuras")
    resumen["dif_dir_sistema_menos_baseline"] = s["m"]["dir"] - b["m"]["dir"]
    guardar_json(resumen, out / "resultados_prueba.json")
    guardar_json({"fecha": datetime.now().isoformat(timespec="seconds"), "seleccion": sel}, sello)

    for nombre in ("baseline", "sistema"):
        m, ci = res[nombre]["m"], res[nombre]["ci"]
        print(f"{nombre:<9} {res[nombre]['rep']:<20} DIR {fmt_ic(m['dir'], ci['dir_ic95'])} | "
              f"FAR {fmt_ic(m['far'], ci['far_ic95'])} | rank-1 {m['rank1']:.3f} | τ {res[nombre]['tau']:.3f}")
    print(f"Diferencia de DIR sistema − baseline: {resumen['dif_dir_sistema_menos_baseline']:+.3f} "
          f"(IC95 pareado {s['ci']['dif_dir_ic95'][0]:+.3f} a {s['ci']['dif_dir_ic95'][1]:+.3f})")
    print(f"Consultas de estudiantes en prueba: {s['m']['n_registradas']} de {s['m']['personas_registradas']} personas; "
          f"desconocidos: {s['m']['n_desconocidas']} de {s['m']['personas_desconocidas']} personas.")
    print(f"Artefacto del sistema en models/sistema (run {resumen['sistema']['run_id']}). Prueba sellada.")


def construir_artefacto(cfg, df, desc, s, run_id):
    """Galería de DESPLIEGUE: todas las fotos de cada estudiante (registro + la de prueba, ya evaluada).
    τ es el de validación. Se guarda todo lo necesario para el servicio y Spark."""
    destino = ruta(cfg["rutas"]["modelos"]) / "sistema"
    destino.mkdir(parents=True, exist_ok=True)
    est = (df.clase != desc).to_numpy()
    G = Galeria(s["X"][est], df.clase[est], s["agreg"])
    G.guardar(destino / "galeria.npz")
    s["vec"].guardar(destino)
    guardar_json({"tipo": "galeria", "representacion": s["rep"], "agregacion": s["agreg"],
                  "umbral": s["tau"], "clases": G.clases + [desc], "clase_desconocido": desc,
                  "imagen": cfg["imagen"], "deteccion": cfg["deteccion"], "run_id": run_id,
                  "n_fotos_galeria": int(est.sum()), "far_objetivo": cfg["galeria"]["far_objetivo"]},
                 destino / "metadata.json")
    return destino


def figura_dir_far(res, desc, archivo, far_obj):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for nombre, estilo in (("sistema", "-"), ("baseline", "--")):
        r = res[nombre]["r"]
        reg = r.verdad != desc
        correcto = (r.top1 == r.verdad)[reg].to_numpy()
        s_reg, s_unk = r.sim[reg].to_numpy(), r.sim[~reg].to_numpy()
        umbrales = np.unique(np.concatenate([s_reg, s_unk, [np.inf]]))
        far = np.array([(s_unk >= t).mean() for t in umbrales])
        dir_ = np.array([((s_reg >= t) & correcto).mean() for t in umbrales])
        ax.plot(np.maximum(far, 1e-4), dir_, estilo, label=f"{nombre} ({res[nombre]['rep']})", drawstyle="steps-post")
    ax.axvline(far_obj, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("FAR (desconocidos aceptados) — escala log")
    ax.set_ylabel("DIR (estudiantes identificados)")
    ax.set_title("Curva DIR–FAR en prueba (cada punto es un umbral)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def mosaico_errores(r, desc, raiz, archivo, anonimizar):
    err = r[(r.verdad != r.pred)].copy()
    if err.empty:
        return
    err = err.reindex(err.sim.sort_values(ascending=False).index)[:8]
    fig, axs = plt.subplots(1, len(err), figsize=(2.2 * len(err), 2.9), squeeze=False)
    for ax, (_, e) in zip(axs[0], err.iterrows()):
        img = cv2.cvtColor(cv2.imread(str(raiz / e.ruta)), cv2.COLOR_BGR2RGB)
        if anonimizar and e.verdad != desc:
            img = cv2.resize(cv2.resize(img, (12, 12)), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        ax.imshow(img)
        tipo = "aceptación falsa" if e.verdad == desc else ("rechazo" if not e.aceptado else "confusión")
        ax.set_title(f"{tipo}\nreal {e.verdad if e.verdad != desc else 'ajeno'} → {e.pred}\n"
                     f"sim {e.sim:.2f} · {e.pose}", fontsize=6)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def cmd_frecuencias(args, cfg):
    """(a) Razón de Fisher por banda radial con identidades de ENTRENAMIENTO.
    (b) Ablación: se filtran las consultas de validación (pasabajos / pasaaltos) y se mide el DIR
        del sistema elegido con τ fijo. Indica de qué frecuencias depende la red."""
    from src.analisis_frecuencias import N_BANDAS, energia_bandas, filtrar, radio_normalizado
    from src.datos.preprocesamiento import preprocesar_cfg

    df, desc = cargar_datos(cfg)
    out = ruta(cfg["rutas"]["figuras"])
    raiz = ruta(cfg["rutas"]["raw"])
    n = cfg["imagen"]["tamano"]
    r_ = radio_normalizado(n)
    tr = df[df.split == "train"]
    tr = tr[tr.groupby("grupo").ruta.transform("size") >= 2]
    feats = np.stack([np.log(energia_bandas(preprocesar_cfg(cv2.imread(str(raiz / p), 0), cfg), r_) + 1e-8)
                      for p in tr.ruta])
    et = tr.grupo.to_numpy()
    mg = feats.mean(0)
    entre, dentro = np.zeros(N_BANDAS), np.zeros(N_BANDAS)
    for c in np.unique(et):
        f = feats[et == c]
        entre += len(f) * (f.mean(0) - mg) ** 2
        dentro += ((f - f.mean(0)) ** 2).sum(0)
    fisher = entre / np.maximum(dentro, 1e-12)
    ciclos = (np.arange(N_BANDAS) + 0.5) / N_BANDAS * n / 2
    pd.DataFrame({"ciclos_por_imagen": ciclos, "fisher": fisher}).to_csv(out / "frecuencias_fisher.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(ciclos, fisher, width=ciclos[1] - ciclos[0], color="#3b6ea5")
    ax.set_xlabel("frecuencia radial (ciclos/imagen, imagen de 112 px)")
    ax.set_ylabel("razón de Fisher (entre / dentro)")
    ax.set_title(f"Poder discriminante por banda — {et.size} fotos de {len(np.unique(et))} personas (train)")
    fig.tight_layout()
    fig.savefig(out / "frecuencias_fisher.png", dpi=150)
    plt.close(fig)
    print("Bandas con mayor razón de Fisher (ciclos/imagen):", np.round(ciclos[np.argsort(-fisher)[:4]], 1))

    sel = leer_json(ruta(cfg["rutas"]["modelos"]) / "seleccion.json")
    rep, agreg = sel["representacion"], sel["agregacion"]
    X, vec = preparar_vectores(cfg, df, rep, incluir_prueba=False)
    r0, tau, G = validar(X, df, desc, agreg, cfg["galeria"]["far_objetivo"])
    est = df[(df.clase != desc) & (df.split == "train")].reset_index(drop=True)
    rostros = [cv2.imread(str(raiz / p)) for p in est.ruta]
    lado = rostros[0].shape[0]
    rr = radio_normalizado(lado)
    filas = []
    for tipo, cortes in [("pasabajos", [0.05, 0.1, 0.2, 0.35, 0.5, 1.5]), ("pasaaltos", [0.0, 0.02, 0.05, 0.1, 0.2])]:
        for corte in cortes:
            filtrados = [np.stack([filtrar(im[..., k], corte, tipo, rr) for k in range(3)], -1) for im in rostros]
            Q = vec.vectorizar(filtrados)
            aciertos = []
            for i in range(len(est)):
                if (est.clase == est.clase[i]).sum() < 2:
                    continue
                # consulta FILTRADA contra la galería leave-one-out (vectores de registro sin filtrar)
                if agreg == "centroide":
                    C = G.C.copy()
                    c = G.clases.index(est.clase[i])
                    resto = G.X[(G.etq == est.clase[i]) & (np.arange(len(G.X)) != i)]
                    m = resto.mean(0)
                    C[c] = m / max(np.linalg.norm(m), 1e-8)
                    s = Q[i] @ C.T
                else:
                    sv = G.X @ Q[i]
                    sv[i] = -np.inf
                    s = np.array([sv[G.etq == c].max() for c in G.clases])
                aciertos.append(s.max() >= tau and G.clases[int(s.argmax())] == est.clase[i])
            filas.append({"filtro": tipo, "corte_rel_nyquist": corte, "corte_ciclos": corte * lado / 2,
                          "DIR_val": float(np.mean(aciertos))})
            print(filas[-1])
    res = pd.DataFrame(filas)
    res.to_csv(out / "frecuencias_ablacion_val.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for tipo, gg in res.groupby("filtro"):
        ax.plot(gg.corte_ciclos, gg.DIR_val, "o-", label=tipo)
    ax.set_xlabel(f"frecuencia de corte (ciclos/imagen, recorte de {lado} px)")
    ax.set_ylabel("DIR (validación, τ fijo)")
    ax.set_title(f"Dependencia espectral de {rep}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "frecuencias_ablacion_val.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("comparar")
    c.add_argument("--representaciones", nargs="+")
    c.add_argument("--integrante", default="equipo")
    e = sub.add_parser("evaluar")
    e.add_argument("--confirmar-prueba", action="store_true")
    e.add_argument("--forzar", action="store_true")
    e.add_argument("--anonimizar", action="store_true")
    e.add_argument("--integrante", default="equipo")
    sub.add_parser("frecuencias")
    args = ap.parse_args()
    cfg = cargar_config()
    {"comparar": cmd_comparar, "evaluar": cmd_evaluar, "frecuencias": cmd_frecuencias}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
