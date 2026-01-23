#ifndef BME280_DRIVER_H
#define BME280_DRIVER_H

#include "main.h"

#define BME280_ADDR (0x76 << 1)

#define BME280_REG_ID          0xD0
#define BME280_REG_RESET       0xE0
#define BME280_REG_CTRL_HUM    0xF2
#define BME280_REG_CTRL_MEAS   0xF4
#define BME280_REG_CONFIG      0xF5
#define BME280_REG_DATA_START  0xF7

typedef struct {
    uint16_t dig_T1;
    int16_t  dig_T2;
    int16_t  dig_T3;

    uint16_t dig_P1;
    int16_t  dig_P2;
    int16_t  dig_P3;
    int16_t  dig_P4;
    int16_t  dig_P5;
    int16_t  dig_P6;
    int16_t  dig_P7;
    int16_t  dig_P8;
    int16_t  dig_P9;

    uint8_t  dig_H1;
    int16_t  dig_H2;
    uint8_t  dig_H3;
    int16_t  dig_H4;
    int16_t  dig_H5;
    int8_t   dig_H6;
} BME280_Calib_t;

HAL_StatusTypeDef BME280_Init(I2C_HandleTypeDef *hi2c);
void BME280_ReadRaw_IT(I2C_HandleTypeDef *hi2c);
void BME280_Compensate(void);

extern float bme_temp, bme_hum, bme_press;

#endif
