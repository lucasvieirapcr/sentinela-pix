"""Contrato das features: nome e significado de cada uma.

Vale para o cálculo histórico (features/historical.py, usado no treino) e para o cálculo em
tempo real da Fase 3. Se uma definição mudar aqui, as duas versões precisam mudar juntas.
"""

from __future__ import annotations

FEATURES: dict[str, str] = {
    "perfil": "perfil do cliente pagador (categoria)",
    "valor": "valor do PIX em R$",
    "valor_sobre_renda": "valor ÷ renda mensal do cliente",
    "idade_conta_origem_dias": "dias desde a abertura da conta que paga",
    "valor_sobre_media_cliente": "valor ÷ média geométrica dos PIX anteriores do cliente",
    "valor_z_cliente": "quantos desvios o log do valor está acima da média do cliente",
    "destinatario_novo": "1 se é o primeiro PIX deste cliente para esta conta",
    "idade_conta_destino_dias": "dias desde a abertura da conta que recebe",
    "idade_chave_destino_dias": "dias desde a criação da chave PIX usada",
    "frac_historico_mesmo_horario": "parte dos PIX anteriores do cliente no mesmo bloco de 3 h",
    "hora": "hora do dia (0 a 23)",
    "idade_dispositivo_horas": "horas desde o primeiro uso do dispositivo",
    "dispositivo_primeira_vez": "1 se é o primeiro PIX do cliente com este dispositivo",
    "n_pix_5min": "PIX anteriores do cliente nos últimos 5 minutos",
    "valor_pix_5min": "soma em R$ desses PIX",
    "n_pix_1h": "PIX anteriores do cliente na última hora",
    "valor_pix_1h": "soma em R$ desses PIX",
    "n_pix_24h": "PIX anteriores do cliente nas últimas 24 horas",
    "valor_pix_24h": "soma em R$ desses PIX",
    # Janela fixa de 30 dias, e não "PIX desde sempre": uma contagem acumulada só cresce com o
    # tempo, e o modelo aprendeu que "muito histórico = seguro" fora do que viu no treino.
    "n_pix_30d": "PIX anteriores do cliente nos últimos 30 dias",
    "valor_pix_30d": "soma em R$ desses PIX",
    "n_recebidos_destino_24h": "PIX que a conta destino recebeu nas últimas 24 h, com este",
    "valor_recebido_destino_24h": "soma em R$ desses PIX",
    "remetentes_distintos_destino_24h": "pagadores distintos da conta destino nas últimas 24 h",
    # Fase 4: vem da detecção diária de anéis (graph/). Só vale a marcação feita antes do PIX.
    "destino_em_anel": "1 se a conta destino já tinha sido marcada como parte de um anel",
}

FEATURE_COLUMNS: list[str] = list(FEATURES)
CATEGORICAL_COLUMNS: list[str] = ["perfil"]
