import json
import os               

class Trollbrain:
    def __init__(self, data_path="data/memoria_ia.json"):
        self.data_path = data_path
        #Dos diccionarios : clave=Palabra, Valor=frecuencia
        self.vocab_toxico= {}
        self.vocab_pro ={}
        self.cargar_memoria()
    def aprender(self, frase, categoria):
        """""Descompone la frase y guarda las palabras en la categoria correcta"""
        palabras = frase.lower().split()

        for palabra in palabras:
            #Filtro basico: Ignorar palabras de menos de 2 letras
            if len(palabra) > 2:
                if categoria == "toxico":
                    #Si existe suma 1, si no existe empieza en 0 y suma 1
                    self.vocab_toxico[palabra] = self.vocab_toxico.get(palabra, 0) + 1
                else:
                    self.vocab_pro[palabra] = self.vocab_pro.get(palabra, 0) + 1    
        self.guardar_memoria()            
    def predecir(self, frase):
        """""aclcula los puntos para cada bando (Algoritmo Naive Bayes Simplificado)"""    
        score_toxico = 0
        score_pro = 0
        detalles =  [] #para explicar por que tomo la decision

        palabras = frase.lower().split()

        for palabra in palabras:
            pt = self.vocab_toxico.get(palabra, 0)
            pp = self.vocab_pro.get(palabra, 0)
            score_toxico += pt
            score_pro += pp

            if pt > 0 or pp > 0:
                detalles.append(f"'{palabra}' (T:{pt} / A:{pp})")
        return score_pro, score_toxico, detalles        

    def guardar_memoria(self):
        datos = {

        "toxico": self.vocab_toxico,
        "pro":self.vocab_pro
            }
        #asegurar que el diccionario existe
        os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
        with open(self.data_path, 'w') as f:
            json.dump(datos, f)

    def cargar_memoria(self):
        if os.path.exists(self.data_path):
            with open(self.data_path, 'r') as f:
                datos = json.load(f)
                self.vocab_toxico = datos.get("toxico", {})
                self.vocab_pro = datos.get("pro", {})
                
        