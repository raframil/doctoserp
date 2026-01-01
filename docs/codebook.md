# Codebook de Classificação — Estudo GLP-1 Doctoralia

**Versão:** 1.0
**Data:** 2026-04-17
**Objetivo:** Definir de forma reprodutível os esquemas de classificação aplicados a cada pergunta de paciente e a cada resposta médica no corpus Doctoralia sobre análogos de GLP-1.

Este codebook serve três audiências: (1) o LLM classificador, que recebe um subconjunto como prompt; (2) codificadores humanos que farão a validação interrater em amostra ≥10%; (3) reviewers e leitores do artigo, que precisam auditar as decisões de classificação.

---

## 1. Unidade de análise

Duas unidades independentes:

- **Pergunta (Q)**: o texto único de pergunta do paciente (anônimo na origem). Uma pergunta por Q&A.
- **Resposta (A)**: cada resposta médica dentro de uma pergunta. Pode haver 0 a N respostas por pergunta (mediana esperada: 2-4).

Pergunta e resposta são classificadas **separadamente** — uma pergunta pode ser sobre efeito adverso e a resposta pode redirecionar para dosagem, por exemplo.

---

## 2. Esquemas de classificação para perguntas (Q)

### 2.1 Tipo de pergunta (`question_type`) — single-label

Categoria primária da dúvida do paciente. Escolher **UMA** (a predominante).

| Código | Rótulo | Definição | Exemplo (paráfrase) |
|--------|--------|-----------|---------------------|
| `efficacy` | Eficácia | Dúvida sobre se o medicamento funciona, para quem, com que magnitude | "Liraglutida funciona para quem tem pré-diabetes?" |
| `side_effect` | Efeito adverso | Relato ou pergunta sobre sintoma atribuído ao medicamento | "Estou com náusea constante desde que comecei, é normal?" |
| `dosing` | Dose / titulação | Dúvida sobre quantidade, escalonamento, frequência, esquecimento | "Posso pular a semana de 0.25 e começar direto em 0.5?" |
| `access_cost` | Acesso / custo | Preço, disponibilidade, cobertura de plano, falta no mercado, compra online | "Plano de saúde cobre Ozempic para obesidade?" |
| `interaction` | Interação medicamentosa | Combinação com outros fármacos, álcool, anticoncepcional, suplementos | "Posso tomar Wegovy junto com anticoncepcional?" |
| `switching` | Troca de medicamento | Mudança entre GLP-1s ou entre GLP-1 e outra classe | "Posso trocar Saxenda por Mounjaro?" |
| `contraindication` | Contraindicação / segurança | Se pode usar dada uma condição clínica pré-existente | "Tenho tireoidite de Hashimoto, posso usar semaglutida?" |
| `compounded` | Manipulado | Questões específicas sobre versão manipulada vs. industrializada | "Manipulado funciona igual ao Ozempic original?" |
| `administration` | Administração | Técnica de aplicação, local, armazenamento, agulha | "Tenho que guardar na geladeira depois de aberto?" |
| `pregnancy_fertility` | Gravidez / fertilidade | Uso durante gestação, amamentação, planejamento reprodutivo | "Posso engravidar tomando Mounjaro?" |
| `discontinuation` | Descontinuação / rebote | Parar o medicamento, efeito rebote, desmame | "Se eu parar, vou recuperar o peso?" |
| `diagnosis_indication` | Indicação / diagnóstico | Se o paciente se encaixa no perfil para usar | "IMC 27 sem comorbidade, posso usar Wegovy?" |
| `other` | Outro | Não se encaixa nas categorias acima (com justificativa em `notes`) | — |

### 2.2 Medicamento(s) mencionado(s) (`medications`) — multi-label

Lista de medicamentos citados na pergunta (nomes canônicos).

**Valores permitidos:** `semaglutide`, `tirzepatide`, `liraglutide`, `dulaglutide`, `exenatide`, `lixisenatide`, `glp1_generic` (quando o paciente fala "GLP-1" sem especificar), `other_drug` (medicamento não-GLP-1 mencionado relevantemente, ex: insulina, metformina)

**Mapeamento de nomes comerciais → genéricos:**
- Ozempic, Wegovy, Rybelsus → `semaglutide`
- Mounjaro, Zepbound → `tirzepatide`
- Saxenda, Victoza → `liraglutide`
- Trulicity → `dulaglutide`

### 2.3 Fase de tratamento (`treatment_phase`) — single-label

Momento da jornada terapêutica em que a pergunta se posiciona. Usa um modelo de 5 fases alinhado à modelagem clínica de referência.

| Código | Rótulo | Definição |
|--------|--------|-----------|
| `pre_initiation` | Pré-início | Paciente ainda não iniciou, está avaliando se deve |
| `initiation` | Iniciação | Primeiras semanas, dose inicial (ex: 0.25mg semaglutida) |
| `titration` | Titulação | Escalonamento de dose (0.5 → 1.0 → 2.4mg, etc) |
| `maintenance` | Manutenção | Dose terapêutica estabilizada, uso crônico |
| `deprescription` | Descontinuação | Parando, ou questionando continuidade |
| `unclear` | Indeterminado | Não há pistas suficientes na pergunta |

### 2.4 Urgência clínica percebida (`urgency`) — single-label

Indicador do nível de preocupação clínica expressa pelo paciente.

| Código | Definição |
|--------|-----------|
| `low` | Curiosidade / planejamento / informação geral |
| `medium` | Sintoma desconfortável mas tolerável, dúvida sobre continuar |
| `high` | Sintoma alarmante relatado, medo de efeito grave, urgência explícita |

### 2.5 Demográficos autoidentificados (`self_reported_demographics`)

Quando o paciente espontaneamente menciona. **Nunca inferir**; apenas extrair o que está explícito.

```json
{
  "age": "integer | null",
  "sex": "female | male | other | null",
  "comorbidities_mentioned": ["string"],  // diabetes_t2, obesity, pcos, hypertension, etc.
  "bmi_mentioned": "number | null"
}
```

---

## 3. Esquemas de classificação para respostas (A)

### 3.1 Postura do médico (`doctor_stance`) — single-label

Como o médico se posiciona frente à pergunta.

| Código | Definição |
|--------|-----------|
| `confirms` | Valida a preocupação/hipótese do paciente ("sim, é efeito comum") |
| `refutes` | Refuta a preocupação/hipótese ("não, isso não é causado pelo medicamento") |
| `qualifies` | Resposta condicional ("depende de X, Y, Z") |
| `defers` | Transfere a decisão ("converse com seu médico", sem dar orientação substantiva) |
| `redirects` | Redireciona para outro tipo de atendimento/especialidade |
| `informs_only` | Fornece informação geral sem tomar posição sobre o caso |

### 3.2 Recomenda consulta presencial (`recommends_consultation`) — boolean

`true` se a resposta contém recomendação explícita de buscar avaliação médica (seja com o próprio respondente ou outro profissional). Muito comum em Doctoralia como fechamento defensivo.

### 3.3 Sintomas mencionados (na resposta) (`symptoms_mentioned`) — lista

Mesmo schema da extração de sintomas da pergunta (ver §4). Capturar sintomas que a resposta valida ou discute, não os que menciona apenas para refutar.

### 3.4 Especialidade do respondente (`specialty`)

Já extraída automaticamente do perfil (URL Doctoralia). Categorias limitadas à taxonomia oficial da plataforma.

---

## 4. Extração de sintomas / efeitos adversos (Q e A)

Aplica-se tanto à pergunta quanto à resposta, como listas independentes.

### 4.1 Estrutura de cada sintoma extraído

```json
{
  "raw_mention": "string",              // trecho curto original (paráfrase)
  "symptom_category": "string",         // categoria do codebook (ver §4.2)
  "meddra_soc": "string",               // System Organ Class MedDRA
  "meddra_pt": "string | null",         // Preferred Term MedDRA (se claro)
  "temporal_pattern": "acute | persistent | intermittent | unclear",
  "attribution_certainty": "certain | probable | possible | unclear"
}
```

### 4.2 Categorias de sintomas (alinhadas a MedDRA SOC)

Categorias primárias esperadas em corpus GLP-1 (baseadas em Sehgal et al., 2026 + labeling FDA/ANVISA):

| Categoria | MedDRA SOC | Exemplos |
|-----------|------------|----------|
| `gastrointestinal` | Gastrointestinal disorders | náusea, vômito, diarreia, constipação, refluxo, dor abdominal |
| `injection_site` | General disorders (site reactions) | dor no local, vermelhidão, coceira, hematoma |
| `psychiatric` | Psychiatric disorders | ansiedade, insônia, humor deprimido, irritabilidade, ideação suicida |
| `reproductive_female` | Reproductive system (female) | irregularidade menstrual, sangramento intermenstrual |
| `reproductive_male` | Reproductive system (male) | disfunção erétil, libido |
| `endocrine_metabolic` | Endocrine / Metabolism | hipoglicemia, alterações de glicemia, aumento de apetite paradoxal |
| `thermoregulatory` | Skin / General (temp-related) | calafrios, ondas de calor, frio |
| `musculoskeletal` | Musculoskeletal | dor muscular, fraqueza, perda de massa magra |
| `hepatobiliary` | Hepatobiliary | colelitíase, pancreatite, elevação de enzimas |
| `cardiovascular` | Cardiac | taquicardia, palpitação, pressão |
| `dermatologic` | Skin | queda de cabelo, pele seca, prurido |
| `neurologic` | Nervous system | tontura, cefaleia, parestesia |
| `general_fatigue` | General | fadiga, mal-estar, sonolência |
| `sensory` | Ear/Eye | alterações de paladar, visão |
| `weight_related` | Metabolism | perda/ganho de peso como sintoma, efeito platô |
| `other` | — | com descrição em `raw_mention` |

### 4.3 Temporal pattern

- `acute`: sintoma presente há poucos dias, ligado à primeira dose ou aumento recente
- `persistent`: sintoma contínuo por semanas
- `intermittent`: vai e volta, padrão cíclico
- `unclear`: sem informação temporal

### 4.4 Attribution certainty

Quão certo é que o sintoma é atribuído ao GLP-1 no texto (não no mundo real).

- `certain`: paciente ou médico afirma causalidade direta
- `probable`: sugere fortemente sem afirmar
- `possible`: menciona junto com o medicamento mas sem vínculo causal explícito
- `unclear`: relação indeterminada

---

## 5. Confiabilidade interrater

- **Amostra de validação**: mínimo 10% do corpus total (~37 Q&As com ~100+ respostas)
- **Codificadores humanos**: 2 independentes (você + 1 revisor clínico)
- **Métrica**: Cohen's kappa para cada variável categórica; ICC para variáveis ordinais
- **Threshold aceitável**: κ ≥ 0.6 (moderate), ideal κ ≥ 0.75 (substantial)
- **Protocolo de discrepância**: discussão → revisão do codebook → re-classificação da amostra

---

## 6. Notas sobre o classificador LLM

- **Modelo**: Claude Sonnet 4 via API (ou equivalente)
- **Temperatura**: 0 (determinismo para reprodutibilidade)
- **Validação**: comparar output do LLM com gold-standard humano na amostra de validação
- **Fallback**: quando o LLM retorna output malformado, marcar o registro para revisão manual
- **Versionamento**: o número da versão deste codebook deve ser gravado em cada registro classificado (`codebook_version`)
