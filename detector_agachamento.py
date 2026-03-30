import cv2
import time
import os
import numpy as np
from ultralytics import YOLO

IDX_QUADRIL_ESQ   = 11
IDX_QUADRIL_DIR   = 12
IDX_JOELHO_ESQ    = 13
IDX_JOELHO_DIR    = 14
IDX_TORNOZELO_ESQ = 15
IDX_TORNOZELO_DIR = 16

META_SEGUNDOS = 30
PASTA_GRAVACOES = "gravacoes"


def calcular_angulo(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def classificar(ang):
    if ang < 140:
        return "AGACHADO", (0, 200, 0)
    elif ang > 165:
        return "EM PE",    (0, 120, 255)
    return "TRANSICAO",    (0, 210, 255)


def barra_progresso(frame, progresso, cor):
    h, w = frame.shape[:2]
    bh, y = 22, h - 22
    cv2.rectangle(frame, (0, y), (w, h), (30, 30, 30), -1)
    cv2.rectangle(frame, (0, y + 2), (int(w * min(progresso, 1.0)), h - 2), cor, -1)
    cv2.putText(frame, f"{int(progresso * 100)}%", (w // 2 - 20, h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def hud(frame, label, cor, ang, tempo_agachado, concluido, gravando):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if concluido:
        cv2.putText(frame, "TESTE CONCLUIDO!", (18, 65),
                    cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 255, 100), 3)
    else:
        cv2.putText(frame, label, (18, 62),
                    cv2.FONT_HERSHEY_DUPLEX, 2.0, cor, 3)

    restante = max(0.0, META_SEGUNDOS - tempo_agachado)
    cv2.putText(frame, f"Agachado: {tempo_agachado:.1f}s / {META_SEGUNDOS}s",
                (w - 360, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)
    cv2.putText(frame, f"Faltam: {restante:.1f}s",
                (w - 360, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)

    # Indicador de gravação (canto superior esquerdo, abaixo do label)
    if gravando:
        cv2.circle(frame, (18, 110), 8, (0, 0, 220), -1)
        cv2.putText(frame, "REC", (32, 116),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)

    cv2.rectangle(frame, (0, 88), (w, 92), cor, -1)
    barra_progresso(frame, tempo_agachado / META_SEGUNDOS, (0, 255, 100) if concluido else cor)


def novo_writer(w, h, fps):
    os.makedirs(PASTA_GRAVACOES, exist_ok=True)
    nome = time.strftime("%Y%m%d_%H%M%S") + ".mp4"
    caminho = os.path.join(PASTA_GRAVACOES, nome)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(caminho, fourcc, fps, (w, h))
    print(f"Gravando em: {caminho}")
    return writer, caminho


def main():
    model = YOLO("yolo11n-pose.pt")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: camera nao encontrada.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_cam = cap.get(cv2.CAP_PROP_FPS) or 30.0

    tempo_agachado = 0.0
    ts_inicio_agach = None
    concluido = False

    writer = None
    gravando = False

    print(f"Objetivo: ficar agachado por {META_SEGUNDOS} segundos continuos.")
    print("Pressione 'q' para sair | 'r' para reiniciar | 'g' para iniciar/parar gravacao")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        agora = time.monotonic()

        ang_esq = ang_dir = 180.0

        if not concluido:
            results = model(frame, verbose=False, conf=0.4)

            for r in results:
                if r.keypoints is None or len(r.keypoints.xy) == 0:
                    continue

                kpts  = r.keypoints.xy[0].cpu().numpy()
                confs = (r.keypoints.conf[0].cpu().numpy()
                         if r.keypoints.conf is not None else np.ones(17))

                def ok(idx):
                    return confs[idx] > 0.3 and not (kpts[idx][0] == 0 and kpts[idx][1] == 0)

                if ok(IDX_QUADRIL_ESQ) and ok(IDX_JOELHO_ESQ) and ok(IDX_TORNOZELO_ESQ):
                    ang_esq = calcular_angulo(kpts[IDX_QUADRIL_ESQ],
                                              kpts[IDX_JOELHO_ESQ],
                                              kpts[IDX_TORNOZELO_ESQ])
                if ok(IDX_QUADRIL_DIR) and ok(IDX_JOELHO_DIR) and ok(IDX_TORNOZELO_DIR):
                    ang_dir = calcular_angulo(kpts[IDX_QUADRIL_DIR],
                                              kpts[IDX_JOELHO_DIR],
                                              kpts[IDX_TORNOZELO_DIR])

                for idx, ang in [(IDX_JOELHO_ESQ, ang_esq), (IDX_JOELHO_DIR, ang_dir)]:
                    if ok(idx):
                        cx, cy = int(kpts[idx][0]), int(kpts[idx][1])
                        cv2.putText(frame, f"{ang:.0f}", (cx + 10, cy),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                frame = r.plot(img=frame, conf=False, labels=False)
                break

        if ang_esq == 180.0 and ang_dir != 180.0:
            ang_medio = ang_dir
        elif ang_dir == 180.0 and ang_esq != 180.0:
            ang_medio = ang_esq
        else:
            ang_medio = (ang_esq + ang_dir) / 2

        label, cor = classificar(ang_medio)

        if not concluido:
            if label == "AGACHADO":
                if ts_inicio_agach is None:
                    ts_inicio_agach = agora
                tempo_agachado += agora - ts_inicio_agach
                ts_inicio_agach = agora
                if tempo_agachado >= META_SEGUNDOS:
                    concluido = True
            else:
                ts_inicio_agach = None
                tempo_agachado = 0.0

        hud(frame, label, cor, ang_medio, tempo_agachado, concluido, gravando)

        if gravando and writer is not None:
            writer.write(frame)

        cv2.imshow("Teste de Agachamento - 30s", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break
        elif tecla == ord('r'):
            tempo_agachado  = 0.0
            ts_inicio_agach = None
            concluido       = False
        elif tecla == ord('g'):
            if not gravando:
                writer, _ = novo_writer(fw, fh, fps_cam)
                gravando = True
            else:
                writer.release()
                writer = None
                gravando = False
                print("Gravacao encerrada.")

    if writer is not None:
        writer.release()
        print("Gravacao salva.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
