from __future__ import annotations

import json
import random
from pathlib import Path

import typer

cli = typer.Typer()

CATEGORIES = {
    "devoluciones": [
        ("Compré {producto} hace {dias} días y quiero devolverlo.", "Puedes solicitar la devolución si estás dentro de los 30 días naturales desde la entrega. Indica el número de pedido y conserva el embalaje original."),
        ("Quiero devolver {producto} personalizado.", "Los productos personalizados no admiten devolución salvo defecto de fabricación. Podemos revisar el caso si nos envías fotos y número de pedido."),
    ],
    "envios": [
        ("Mi pedido de {importe} euros, ¿tiene envío gratis?", "El envío estándar es gratuito para pedidos superiores a 49 euros. Si el importe es inferior, el coste se muestra en checkout."),
        ("¿Cuánto tarda un envío internacional a {pais}?", "Los pedidos internacionales suelen tardar entre 5 y 12 días laborables, según destino y posibles trámites de aduanas."),
    ],
    "reembolsos": [
        ("Ya devolví {producto}. ¿Cuándo llega el reembolso?", "El reembolso se procesa normalmente entre 5 y 10 días laborables después de recibir y revisar el producto en almacén."),
    ],
    "tracking": [
        ("No he recibido el seguimiento de mi pedido.", "Cuando el pedido sale del almacén enviamos un correo con el número de seguimiento. Revisa spam o indícanos tu número de pedido para comprobarlo."),
    ],
}

PRODUCTOS = ["unas zapatillas", "una mochila", "un teclado", "una chaqueta", "unos auriculares"]
PAISES = ["Francia", "Alemania", "Portugal", "Italia", "Suiza"]


@cli.command()
def main(output: str = "data/processed/ecommerce_es.jsonl", n: int = 120, seed: int = 42) -> None:
    random.seed(seed)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for _ in range(n):
        category = random.choice(list(CATEGORIES))
        template, answer = random.choice(CATEGORIES[category])
        input_text = template.format(
            producto=random.choice(PRODUCTOS),
            dias=random.randint(1, 45),
            importe=random.choice([25, 39, 49, 55, 120]),
            pais=random.choice(PAISES),
        )
        rows.append(
            {
                "instruction": "Responde al cliente siguiendo la política de la tienda.",
                "input": input_text,
                "output": answer,
                "category": category,
            }
        )
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Escritos {len(rows)} ejemplos en {out}")


if __name__ == "__main__":
    cli()
