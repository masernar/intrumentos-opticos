#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import serial
import time
import numpy as np
import sys

# --- CONFIGURACIÓN ---
SERIAL_PORT = '/dev/ttyACM0'  
BAUD_RATE = 115200
CAMERA_INDEX = 2 

# Variables Globales de Estado
metrica_actual = 'energia' # Por defecto usamos la del Paper
roi_bbox = None # Guardará la tupla (x, y, w, h) seleccionada manualmente

# --- INICIALIZACIÓN ---
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2) 
    print(f"[OK] Conectado al STM32 en {SERIAL_PORT}")
except Exception as e:
    print(f"[ERROR] No se pudo conectar al Serial: {e}")
    # sys.exit() 
    ser = None

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("[ERROR] No se puede abrir la cámara")
    sys.exit()

# --- FUNCIONES DE CONTROL ---

def mover_motor(comando):
    """ Envía comando al STM32 (o simula si no hay conexión) """
    if ser is None: 
        # print(f"[SIMULACION] Motor: {comando}") # Descomentar para depurar
        time.sleep(0.1)
        return

    ser.write(comando.encode())
    if comando in ['F', 'B']: 
        time.sleep(0.5)
    else: 
        time.sleep(0.3)
    ser.reset_input_buffer()

def obtener_roi_imagen(gray_frame):
    """
    Recorta la imagen basándose en la selección manual (roi_bbox).
    Si no hay selección manual, define un comportamiento por defecto.
    """
    global roi_bbox
    
    # 1. Si el usuario seleccionó un ROI manualmente
    if roi_bbox is not None:
        x, y, w, h = roi_bbox
        # Verificación de seguridad (que no se salga de la imagen)
        if w > 0 and h > 0:
            roi = gray_frame[y:y+h, x:x+w]
            if roi.size > 0:
                return roi
    
    # 2. Si NO hay selección manual, usamos una lógica por defecto
    # (Usamos un recorte central genérico de 400x400 para no procesar bordes negros)
    h, w = gray_frame.shape
    tam = 400
    if h < tam or w < tam: # Si la imagen es pequeña, usar toda
        return gray_frame
        
    cy, cx = h // 2, w // 2
    y1 = max(0, cy - tam//2)
    x1 = max(0, cx - tam//2)
    return gray_frame[y1:y1+tam, x1:x1+tam]

def calcular_metrica(frame, metodo):
    """ 
    Calcula el score de enfoque en el ROI seleccionado.
    """
    # 1. Preprocesamiento general
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. OBTENER EL ROI (Manual o Automático)
    roi = obtener_roi_imagen(gray)
    
    # Si el ROI es inválido o muy pequeño, retornamos 0
    if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
        return 0.0

    # --- ALGORITMOS ---

    if metodo == 'laplaciano':
        # Varianza del Laplaciano
        return cv2.Laplacian(roi, cv2.CV_64F).var()
        
    elif metodo == 'varianza':
        # Varianza de Intensidad
        return np.var(roi)
        
    elif metodo == 'espectral':
        # FFT en el ROI seleccionado
        f = np.fft.fft2(roi)
        fshift = np.fft.fftshift(f)
        power_spectrum = np.abs(fshift) ** 2 
        
        rows, cols = roi.shape
        crow, ccol = rows // 2, cols // 2
        y, x = np.ogrid[-crow:rows-crow, -ccol:cols-ccol]
        r2 = x*x + y*y 
        
        weighted_sum = np.sum(power_spectrum * r2)
        total_energy = np.sum(power_spectrum)
        
        if total_energy == 0: return 0.0
        return (weighted_sum / total_energy) / 10000.0

    elif metodo == 'energia':
        # Modified Enclosed Energy (Garcia-Sucerquia et al.)
        
        img_float = roi.astype(np.float64)
        total_energy = np.sum(img_float)
        if total_energy == 0: return 0.0
        
        # Centro de Masa (CoM) RELATIVO al ROI
        y_idxs, x_idxs = np.indices(roi.shape)
        com_x = np.sum(x_idxs * img_float) / total_energy
        com_y = np.sum(y_idxs * img_float) / total_energy
        
        # Distancias al CoM
        r2 = (x_idxs - com_x)**2 + (y_idxs - com_y)**2
        distancias = np.sqrt(r2)
        
        # Ordenamiento y Energía Acumulada
        flat_dist = distancias.flatten()
        flat_val = img_float.flatten()
        
        sorted_indices = np.argsort(flat_dist)
        
        cumulative_energy = np.cumsum(flat_val[sorted_indices])
        cumulative_energy_norm = cumulative_energy / total_energy
        
        # Buscar radio del 90%
        umbral = 0.90
        idx_threshold = np.argmax(cumulative_energy_norm > umbral)
        radio_encerrado = flat_dist[sorted_indices[idx_threshold]]
        
        # Retornar inverso (queremos maximizar el score cuando el radio es mínimo)
        return 100.0 / (radio_encerrado + 1e-5)
    
    return 0.0

def ejecutar_autoenfoque(metodo_seleccionado):
    """ Rutina de autoenfoque """
    print(f"\n--- INICIANDO AUTOENFOQUE [{metodo_seleccionado.upper()}] ---")
    if roi_bbox:
        print(f"   [INFO] Usando ROI manual: {roi_bbox}")
    else:
        print(f"   [INFO] Usando ROI automático (centro)")

    # 1. BARRIDO GRUESO
    print(">> Etapa 1: Barrido Grueso")
    max_score = -1
    best_step = 0
    
    RANGO_BARRIDO = 20
    
    for i in range(RANGO_BARRIDO):
        ret, frame = cap.read()
        if not ret: break
        
        score = calcular_metrica(frame, metodo_seleccionado)
        
        print(f"   Step {i}: Score = {score:.4f}")
        
        if score > max_score:
            max_score = score
            best_step = i
            
        mover_motor('F')
        
        # Dibujar ROI si existe para visualización
        if roi_bbox:
            rx, ry, rw, rh = roi_bbox
            cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), (255, 0, 0), 2)
            
        cv2.imshow('Microscopio', frame)
        cv2.waitKey(1)

    print(f">> Pico paso {best_step}. Regresando...")
    
   # ---------------------------------------------------------
    # 2. RETORNO CON ANTI-BACKLASH (CORRECCIÓN DE HOLGURA)
    # ---------------------------------------------------------
    pasos_para_volver = RANGO_BARRIDO - best_step
    
    # Cantidad de pasos extra para asegurar que se tensen los engranajes.
    # Empieza con 5. Si tu riel tiene mucho juego, sube a 10 o 20.
    PASOS_BACKLASH = 5 
    
    print(f">> Regresando al pico con compensación de holgura ({PASOS_BACKLASH} pasos extra)...")
    
    # A) Retrocedemos hasta el punto deseado + el extra
    total_atras = pasos_para_volver + PASOS_BACKLASH
    for _ in range(total_atras):
        mover_motor('B')
        # Pequeña pausa visual opcional
        # cv2.imshow('Microscopio', frame); cv2.waitKey(1)

    time.sleep(0.3) # Pausa para estabilizar mecánica
    
    # B) Avanzamos los pasos extra (recuperación)
    # Ahora llegamos al punto exacto pero EMPUJANDO ('F'), igual que en el barrido.
    print(f">> Recuperando holgura (Avanzando {PASOS_BACKLASH})...")
    for _ in range(PASOS_BACKLASH):
        mover_motor('F')
        # cv2.imshow('Microscopio', frame); cv2.waitKey(1)
        
    print(">> Posición recuperada. Iniciando ajuste fino...")
    # ---------------------------------------------------------
        
    # 3. AJUSTE FINO
    print(">> Etapa 2: Ajuste Fino")
    last_score = -1
    ret, frame = cap.read()
    last_score = calcular_metrica(frame, metodo_seleccionado)
    
    direccion = 'u'
    
    for i in range(12): 
        mover_motor(direccion)
        
        ret, frame = cap.read()
        curr_score = calcular_metrica(frame, metodo_seleccionado)
        
        print(f"   Fino {i} ({direccion}): Score = {curr_score:.4f}")
        
        if curr_score < last_score:
            if direccion == 'u': direccion = 'd'
            else: direccion = 'u'
        else:
            last_score = curr_score
            
        if roi_bbox:
            rx, ry, rw, rh = roi_bbox
            cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), (255, 0, 0), 2)

        cv2.imshow('Microscopio', frame)
        cv2.waitKey(1)
            
    print("--- ENFOQUE FINALIZADO ---\n")

def seleccionar_roi_manual(frame):
    """ Abre interfaz gráfica para seleccionar ROI """
    global roi_bbox
    print("\n--- SELECCIÓN DE ROI MANUAL ---")
    print("1. Dibuja un recuadro con el mouse.")
    print("2. Presiona SPACE o ENTER para confirmar.")
    print("3. Presiona 'c' para cancelar la selección.")
    
    # selectROI bloquea la ejecución hasta que el usuario termine
    bbox = cv2.selectROI("SELECCIONAR ROI (Enter: Confirmar, c: Cancelar)", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("SELECCIONAR ROI (Enter: Confirmar, c: Cancelar)")
    
    # Si bbox es (0,0,0,0) significa que el usuario canceló
    if bbox is not None and bbox[2] > 0 and bbox[3] > 0:
        roi_bbox = bbox
        print(f"[OK] ROI fijado en: {roi_bbox}")
    else:
        print("[CANCELADO] No se seleccionó ROI.")

def mostrar_menu_consola(frame_actual):
    """ Pausa el video y pide input en la terminal """
    global metrica_actual, roi_bbox
    print("\n" + "="*50)
    print("      MENÚ DE CONTROL")
    print("="*50)
    print(f"Métrica actual: {metrica_actual.upper()}")
    print(f"ROI actual: {'MANUAL' if roi_bbox else 'AUTO (Centro)'}")
    print("-" * 20)
    print("1. Ejecutar AUTOENFOQUE")
    print("2. Seleccionar ROI Manualmente (GUI)")
    print("3. Borrar ROI (Volver a Auto/Centro)")
    print("-" * 20)
    print("4. Métrica: LAPLACIANO")
    print("5. Métrica: VARIANZA")
    print("6. Métrica: ESPECTRAL")
    print("7. Métrica: ENERGÍA ENCERRADA")
    print("-" * 20)
    print("9. Volver al video")
    print("0. Salir")
    
    opcion = input("Opción: ")
    
    if opcion == '1':
        ejecutar_autoenfoque(metrica_actual)
    elif opcion == '2':
        seleccionar_roi_manual(frame_actual)
    elif opcion == '3':
        roi_bbox = None
        print("ROI Reiniciado a Automático.")
    elif opcion == '4': metrica_actual = 'laplaciano'
    elif opcion == '5': metrica_actual = 'varianza'
    elif opcion == '6': metrica_actual = 'espectral'
    elif opcion == '7': metrica_actual = 'energia'
    elif opcion == '0':
        return False 
    
    return True 

# --- BUCLE PRINCIPAL (Display) ---
print("Sistema listo.")
print("Teclas: 'm'=Menu, 'r'=ROI, 'c'=Borrar ROI, 'q'=Salir")

running = True
while running:
    ret, frame = cap.read()
    if not ret: break

    # Dibujar el ROI si existe para que el usuario sepa que está activo
    if roi_bbox is not None:
        x, y, w, h = roi_bbox
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, "ROI MANUAL", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Calcular score en tiempo real (para visualizar)
    score_vis = calcular_metrica(frame, metrica_actual)
    
    # Textos en pantalla
    cv2.putText(frame, f"Metrica: {metrica_actual}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Score: {score_vis:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "'r': ROI / 'c': Clear / 'm': Menu", (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow('Microscopio', frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        running = False
    elif key == ord('m'):
        running = mostrar_menu_consola(frame)
    elif key == ord('r'):
        # Acceso rápido para seleccionar ROI sin entrar al menú
        seleccionar_roi_manual(frame)
    elif key == ord('c'):
        # Acceso rápido para borrar ROI
        roi_bbox = None
        print("[INFO] ROI Manual eliminado.")

# Limpieza
cap.release()
cv2.destroyAllWindows()
if ser is not None: ser.close()