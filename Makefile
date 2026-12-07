# Planificación multiobjetivo de rutas de drones - DAA Actividad 2
# (en Windows, sin make: python ejecutar.py)
PYTHON ?= python3
REPS ?= 5
BB_TIME ?= 30
INST ?= datos/instancias/drones_N10.json
ALGO ?= all

.PHONY: run instances experiments scaling analyze solve demo test clean

## make run: pipeline completo (instancias -> experimentos -> métricas y gráficas)
run: test instances experiments scaling analyze

instances:
	$(PYTHON) -m bench.gen_instances

experiments:
	$(PYTHON) -m bench.run_experiments --reps $(REPS) --bb-time $(BB_TIME)

scaling:
	$(PYTHON) -m bench.bb_scaling

analyze:
	$(PYTHON) -m bench.analyze

## make solve INST=mi_mapa.json ALGO=mosa : resuelve una instancia concreta
solve:
	$(PYTHON) main.py --instance $(INST) --algo $(ALGO) --time-limit $(BB_TIME)

demo:
	$(PYTHON) ejecutar.py --demo

test:
	$(PYTHON) -m unittest discover -s tests -v

clean:
	rm -rf resultados/crudos resultados/resumen.* resultados/*.png
