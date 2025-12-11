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
CAMERA_INDEX = 0 

# Variables Globales de Estado
metrica_actual = 'laplaciano' # Por defecto

# --- INICIALIZACIÓN ---
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2) 
    print(f"[OK] Conectado al STM32 en {SERIAL_PORT}")
except Exception as e:
    print(f"[ERROR] No se pudo conectar al Serial: {e}")
    # sys.exit() # Comentado para pruebas sin motor conectado
    ser = None

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("[ERROR] No se puede abrir la cámara")
    sys.exit()

# --- FUNCIONES DE CONTROL ---

def mover_motor(comando):
    """ Envía comando al STM32 """
    if ser is None: 
        print(f"[SIMULACION] Motor: {comando}")
        time.sleep(0.1)
        return

    ser.write(comando.encode())
    # Tiempos de espera según el tipo de movimiento
    if comando in ['F', 'B']: # Movimientos largos
        time.sleep(0.3)
    else: # Movimientos cortos ('u', 'd')
        time.sleep(0.1)
    ser.reset_input_buffer()

def calcular_metrica(frame, metodo='laplaciano'):
    """ 
    Calcula el puntaje de enfoque según el método seleccionado.
    Retorna: float (Score)
    """
    # Convertir a escala de grises una sola vez
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    if metodo == 'laplaciano':
        # Varianza del Laplaciano (Detección de bordes)
        # Sensible a bordes finos. Estándar de la industria.
        val = cv2.Laplacian(gray, cv2.CV_64F).var()
        return val
        
    elif metodo == 'varianza':
        # Varianza de la intensidad de píxeles (Histogram spread)
        # Bueno si la imagen tiene negros muy negros y blancos muy blancos (Shadowgraphy)
        return np.var(gray)
        
    elif metodo == 'espectral':
        # Métrica basada en FFT (Transformada de Fourier)
        # Una imagen enfocada tiene más energía en altas frecuencias.
        # 1. Calcular FFT 2D
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        # 2. Calcular Espectro de Magnitud (Logarítmico para escala manejable)
        magnitude = 20 * np.log(np.abs(fshift) + 1e-10) # +1e-10 evita log(0)
        # 3. La media de la magnitud suele subir cuando hay más detalles (frecuencias altas)
        return np.mean(magnitude)
    
    return 0.0

def ejecutar_autoenfoque(metodo_seleccionado):
    """ Rutina completa de barrido y ajuste fino """
    print(f"\n--- INICIANDO AUTOENFOQUE [{metodo_seleccionado.upper()}] ---")
    
    # 1. BARRIDO GRUESO
    print(">> Etapa 1: Barrido Grueso")
    max_score = -1
    best_step = 0
    scores = []
    
    # Supongamos un rango seguro de 20 pasos 'F' (Forward)
    # NOTA: Asegúrate de tener espacio físico o usar fines de carrera
    RANGO_BARRIDO = 20
    
    for i in range(RANGO_BARRIDO):
        ret, frame = cap.read()
        if not ret: break
        
        score = calcular_metrica(frame, metodo_seleccionado)
        scores.append(score)
        
        print(f"   Step {i}: Score = {score:.2f}")
        
        if score > max_score:
            max_score = score
            best_step = i
            
        mover_motor('F')
        
        # Pequeña visualización durante el proceso
        cv2.imshow('Microscopio', frame)
        cv2.waitKey(1)

    print(f">> Pico encontrado en paso {best_step}. Regresando...")
    
    # 2. RETORNO
    pasos_atras = RANGO_BARRIDO - best_step
    for _ in range(pasos_atras):
        mover_motor('B')
        
    # 3. AJUSTE FINO (Hill Climbing)
    print(">> Etapa 2: Ajuste Fino (Hill Climbing)")
    last_score = -1
    # Leemos el frame actual tras regresar
    ret, frame = cap.read()
    last_score = calcular_metrica(frame, metodo_seleccionado)
    
    direccion = 'u' # up (fino adelante)
    
    for i in range(12): # Intentos limitados para no oscilar eternamente
        mover_motor(direccion)
        
        ret, frame = cap.read()
        curr_score = calcular_metrica(frame, metodo_seleccionado)
        
        print(f"   Fino {i} ({direccion}): Score = {curr_score:.2f}")
        
        if curr_score < last_score:
            # Si el foco baja, nos pasamos -> Invertir dirección
            print("   [!] Foco empeoró, invirtiendo dirección.")
            if direccion == 'u': direccion = 'd'
            else: direccion = 'u'
        else:
            # Si mejora, actualizamos el record
            last_score = curr_score
            
        # Visualización rápida
        cv2.imshow('Microscopio', frame)
        cv2.waitKey(1)
            
    print("--- ENFOQUE FINALIZADO ---\n")

def mostrar_menu_consola():
    """ Pausa el video y pide input en la terminal """
    global metrica_actual
    print("\n" + "="*40)
    print("      MENÚ DE CONTROL DE MICROSCOPIO")
    print("="*40)
    print(f"Métrica actual: {metrica_actual.upper()}")
    print("1. Re-Enfocar ahora")
    print("2. Cambiar a métrica: LAPLACIANO")
    print("3. Cambiar a métrica: VARIANZA (Intensidad)")
    print("4. Cambiar a métrica: ESPECTRAL (FFT)")
    print("5. Volver al video")
    print("6. Salir")
    
    opcion = input("Selecciona una opción (1-6): ")
    
    if opcion == '1':
        ejecutar_autoenfoque(metrica_actual)
    elif opcion == '2':
        metrica_actual = 'laplaciano'
        print("Métrica cambiada a LAPLACIANO")
    elif opcion == '3':
        metrica_actual = 'varianza'
        print("Métrica cambiada a VARIANZA")
    elif opcion == '4':
        metrica_actual = 'espectral'
        print("Métrica cambiada a ESPECTRAL")
    elif opcion == '6':
        print("Saliendo...")
        return False # False indica cerrar programa
    
    return True # True indica continuar

# --- BUCLE PRINCIPAL (Display) ---
print("Sistema listo.")
print("Presiona 'm' en la ventana de video para abrir el MENU.")
print("Presiona 'q' para salir directamente.")

running = True
while running:
    ret, frame = cap.read()
    if not ret: break

    # Calcular score solo para mostrar en pantalla
    score_vis = calcular_metrica(frame, metrica_actual)
    
    # Dibujar info en pantalla
    cv2.putText(frame, f"Metrica: {metrica_actual}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Score: {score_vis:.1f}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "'m': Menu / 'q': Salir", (10, frame.shape[0]-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow('Microscopio', frame)

    # Captura de teclado (1ms de espera)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        running = False
    elif key == ord('m'):
        # Al presionar 'm', el video se congelará y pasamos a la consola
        running = mostrar_menu_consola()

# Limpieza
cap.release()
cv2.destroyAllWindows()
if ser is not None: ser.close()