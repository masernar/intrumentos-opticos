#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 29 14:53:45 2025

@author: mateusi
"""

import cv2
import serial
import time
import numpy as np
import sys

# --- CONFIGURACIÓN ---
SERIAL_PORT = '/dev/ttyACM0'  # Revisa esto en tu Linux
BAUD_RATE = 115200
CAMERA_INDEX = 0  # 0 suele ser la webcam integrada, 1 la USB externa (prueba)

# Inicializar Serial
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2) # Esperar a que el STM32 se reinicie al abrir puerto
    print(f"Conectado al STM32 en {SERIAL_PORT}")
except:
    print("Error conectando al Serial...")
    sys.exit() # <--- Cambia exit() por sys.exit()
# Inicializar Cámara
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("No se puede abrir la cámara")
    sys.exit()

# --- FUNCIONES ---

def mover_motor(comando):
    """ Envía un char al STM32 y espera (simulado) """
    ser.write(comando.encode()) # Envia bytes (ej: b'F')
    
    # IMPORTANTE: Esperar a que el motor termine de moverse físicamente
    # Si enviaste un movimiento largo ('F'), espera más.
    if comando in ['F', 'B']:
        time.sleep(0.3) # 300ms para 50 pasos
    else:
        time.sleep(0.1) # 100ms para 5 pasos
        
    # Limpiar buffer de entrada si el STM32 manda respuesta
    ser.reset_input_buffer()

def calcular_nitidez(frame):
    """ Calcula la Varianza del Laplaciano (El 'Focus Score') """
    # 1. Convertir a escala de grises
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 2. Aplicar Laplaciano
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    # 3. Calcular varianza (mientras más alto, más bordes nítidos hay)
    score = laplacian.var()
    return score

# --- BUCLE PRINCIPAL DE AUTOENFOQUE ---
print("Iniciando Autoenfoque...")

# 1. BARRIDO GRUESO (Encontrar la zona aproximada)
# Estrategia: Mover siempre en una dirección y buscar el pico máximo
max_score = 0
best_position_index = 0
scores = []

# Supongamos que barremos 20 pasos gruesos hacia adelante
for i in range(20):
    ret, frame = cap.read()
    if not ret: break
    
    score = calcular_nitidez(frame)
    print(f"Paso {i}: Score = {score:.2f}")
    scores.append(score)
    
    if score > max_score:
        max_score = score
        best_position_index = i
        
    # Mover adelante
    mover_motor('F')

print(f"Pico encontrado en el paso {best_position_index}. Regresando...")

# 2. REGRESAR AL PICO
# Calcular cuantos pasos hacia atrás hay que dar
pasos_atras = 20 - best_position_index
for _ in range(pasos_atras):
    mover_motor('B') 

# Ahora estamos (teóricamente) cerca del mejor foco.
# 3. AJUSTE FINO (Hill Climbing Local)
print("Iniciando ajuste fino...")
last_score = 0
direccion = 'u' # Empezamos moviendo "up" fino

for _ in range(10): # Intentos de ajuste fino
    ret, frame = cap.read()
    current_score = calcular_nitidez(frame)
    print(f"Fino: Score = {current_score:.2f}")

    if current_score < last_score:
        # Si el foco empeoró, nos pasamos. Invertir dirección.
        if direccion == 'u': direccion = 'd'
        else: direccion = 'u'
        print("Invirtiendo dirección...")
    
    last_score = current_score
    mover_motor(direccion)

print("Enfoque terminado.")

# Mostrar video final
while True:
    ret, frame = cap.read()
    score = calcular_nitidez(frame)
    cv2.putText(frame, f"Foco: {score:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Microscopio', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
ser.close()