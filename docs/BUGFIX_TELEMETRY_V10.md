# Telemetry contract bug fixed in v10

Ошибка:

```text
AttributeError:
'ControllerDebug' object has no attribute 'gain_scale'
```

Причина была не в MuJoCo.

`ControllerDebug` уже имел два разных startup коэффициента:

```text
inner_gain_scale
outer_gain_scale
```

а старый console formatter всё ещё ожидал:

```text
gain_scale
```

Это обычная проблема эволюции интерфейса между модулями.

Исправление:

```text
ConsoleTelemetrySink
    -> uses the exact current ControllerDebug fields
```

Дополнительно появился unit test:

```text
tests/test_telemetry_contract_v10.py
```

Он создаёт настоящий `ControllerDebug` и вызывает `publish()`. Если поля снова
разойдутся, тест упадёт до запуска интерактивной симуляции.
