import time

# Início da contagem do tempo
start_time = time.time()

# Seu código aqui
# ------------------------------------------------
# Simulação de código com pausa de 5 segundos
time.sleep(5)
# ------------------------------------------------

# Fim da contagem do tempo
end_time = time.time()

# Tempo total em segundos
elapsed_seconds = end_time - start_time

# Converter para horas
elapsed_hours = elapsed_seconds / 3600

print(f"Tempo de execução: {elapsed_hours:.4f} horas")
