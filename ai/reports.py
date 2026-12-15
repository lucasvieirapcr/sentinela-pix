"""Relatos sintéticos de clientes, com o tipo de golpe certo, para avaliar a classificação.

São relatos curtos de quem sofreu (ou não) um golpe, no nível de um material de prevenção:
contam o que aconteceu do ponto de vista do cliente, sem roteiro do golpista. Parte deles não
usa as palavras óbvias, para a avaliação medir entendimento e não só palavra-chave.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUCLEOS: dict[str, list[str]] = {
    "falso_parente": [
        "recebi mensagem de alguém dizendo ser minha filha, com número novo, pedindo um PIX "
        "urgente para pagar uma conta",
        "uma pessoa com a foto do meu sobrinho pediu dinheiro emprestado e prometeu devolver "
        "amanhã; depois falei com ele e não era ele",
        "achei que estava conversando com minha mãe no aplicativo, ela disse que o celular "
        "tinha quebrado e precisava de ajuda",
        "um contato que parecia ser um amigo antigo pediu uma transferência rápida e sumiu depois",
    ],
    "falsa_central": [
        "me ligaram dizendo ser do banco, falaram de uma compra suspeita e pediram para eu "
        "transferir o saldo para uma conta segura",
        "um atendente disse que minha conta seria bloqueada e que eu precisava fazer um PIX de "
        "teste para manter o acesso",
        "a pessoa sabia meu nome e parte dos meus dados, disse que era do setor de segurança e "
        "me orientou a mover o dinheiro",
        "recebi uma ligação de um suposto gerente falando de um empréstimo que eu não pedi e "
        "precisava estornar",
    ],
    "falsa_venda": [
        "comprei um celular num anúncio com preço bom, paguei por PIX e o vendedor parou de "
        "responder",
        "paguei a reserva de uma casa de temporada e quando cheguei o endereço não existia",
        "fiz o pagamento de ingressos para um show e nunca recebi nada",
        "encomendei móveis de uma página na internet e a entrega nunca aconteceu",
    ],
    "falso_investimento": [
        "entrei num grupo que prometia rendimento de 5% por dia e transferi minhas economias",
        "uma plataforma mostrava meu lucro crescendo, mas quando tentei sacar pediram mais "
        "depósitos",
        "um conhecido me indicou uma aplicação com retorno garantido e agora ninguém atende",
        "mandei dinheiro para operar em moeda digital com um suposto especialista e perdi tudo",
    ],
    "conta_invadida": [
        "não reconheço esse PIX, eu estava dormindo na hora",
        "meu celular foi roubado ontem e hoje apareceram transferências que eu não fiz",
        "abri o aplicativo e vi que saiu dinheiro da minha conta sem eu saber",
        "alguém mudou minha senha e fez vários PIX para pessoas que eu não conheço",
    ],
    "nao_e_golpe": [
        "fui eu que fiz o PIX, só errei o valor e queria saber como corrigir",
        "reconheço a transferência, era o pagamento do aluguel deste mês",
        "eu mesmo paguei, mas me arrependi da compra e queria cancelar",
        "o PIX é meu, mandei para minha irmã, está tudo certo",
    ],
}

ABERTURAS = ["", "Bom dia. ", "Olá, preciso de ajuda. ", "Quero registrar uma contestação. "]
FECHAMENTOS = ["", " O que eu faço?", " Gostaria de saber se dá para recuperar.", " Obrigado."]


def synthetic_reports(n_por_tipo: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for tipo, nucleos in NUCLEOS.items():
        for i in range(n_por_tipo):
            nucleo = nucleos[i % len(nucleos)]
            texto = (
                rng.choice(ABERTURAS)
                + nucleo[0].upper()
                + nucleo[1:]
                + "."
                + rng.choice(FECHAMENTOS)
            )
            rows.append({"relato_id": f"rel_{tipo}_{i:03d}", "tipo": tipo, "relato": texto})
    return pd.DataFrame(rows)
