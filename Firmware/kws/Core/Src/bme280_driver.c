#include "bme280_driver.h"
#include <string.h>

BME280_Calib_t calib;
uint8_t raw_buffer[8];
int32_t t_fine;
float bme_temp, bme_hum, bme_press;

HAL_StatusTypeDef BME280_Init(I2C_HandleTypeDef *hi2c) {
    uint8_t id;
    HAL_I2C_Mem_Read(hi2c, BME280_ADDR, BME280_REG_ID, 1, &id, 1, 100);
    if (id != 0x60) return HAL_ERROR;

    uint8_t reset_cmd = 0xB6;
    HAL_I2C_Mem_Write(hi2c, BME280_ADDR, BME280_REG_RESET, 1, &reset_cmd, 1, 100);
    HAL_Delay(10);

    uint8_t calib_buf[25];
    HAL_I2C_Mem_Read(hi2c, BME280_ADDR, 0x88, 1, calib_buf, 25, 100);
    calib.dig_T1 = (calib_buf[1] << 8) | calib_buf[0];
    calib.dig_T2 = (calib_buf[3] << 8) | calib_buf[2];
    calib.dig_T3 = (calib_buf[5] << 8) | calib_buf[4];
    calib.dig_P1 = (calib_buf[7] << 8) | calib_buf[6];
    calib.dig_P2 = (calib_buf[9] << 8) | calib_buf[8];
    calib.dig_P3 = (calib_buf[11] << 8) | calib_buf[10];
    calib.dig_P4 = (calib_buf[13] << 8) | calib_buf[12];
    calib.dig_P5 = (calib_buf[15] << 8) | calib_buf[14];
    calib.dig_P6 = (calib_buf[17] << 8) | calib_buf[16];
    calib.dig_P7 = (calib_buf[19] << 8) | calib_buf[18];
    calib.dig_P8 = (calib_buf[21] << 8) | calib_buf[20];
    calib.dig_P9 = (calib_buf[23] << 8) | calib_buf[22];
    calib.dig_H1 = calib_buf[24];

    HAL_I2C_Mem_Read(hi2c, BME280_ADDR, 0xE1, 1, calib_buf, 7, 100);
    calib.dig_H2 = (calib_buf[1] << 8) | calib_buf[0];
    calib.dig_H3 = calib_buf[2];
    calib.dig_H4 = (calib_buf[3] << 4) | (calib_buf[4] & 0x0F);
    calib.dig_H5 = (calib_buf[5] << 4) | (calib_buf[4] >> 4);
    calib.dig_H6 = (int8_t)calib_buf[6];

    uint8_t ctrl_hum = 0x01;
    HAL_I2C_Mem_Write(hi2c, BME280_ADDR, BME280_REG_CTRL_HUM, 1, &ctrl_hum, 1, 100);
    uint8_t config = 0xA0;
    HAL_I2C_Mem_Write(hi2c, BME280_ADDR, BME280_REG_CONFIG, 1, &config, 1, 100);
    uint8_t ctrl_meas = 0x27;
    HAL_I2C_Mem_Write(hi2c, BME280_ADDR, BME280_REG_CTRL_MEAS, 1, &ctrl_meas, 1, 100);

    return HAL_OK;
}

void BME280_ReadRaw_IT(I2C_HandleTypeDef *hi2c) {
    HAL_I2C_Mem_Read_IT(hi2c, BME280_ADDR, BME280_REG_DATA_START, 1, raw_buffer, 8);
}


void BME280_Compensate() {
    int32_t adc_P = (raw_buffer[0] << 12) | (raw_buffer[1] << 4) | (raw_buffer[2] >> 4);
    int32_t adc_T = (raw_buffer[3] << 12) | (raw_buffer[4] << 4) | (raw_buffer[5] >> 4);
    int32_t adc_H = (raw_buffer[6] << 8) | raw_buffer[7];

    int32_t var1, var2, var3, var4, var5, var6, T;
    int32_t bme_temp_min = -4000;
    int32_t bme_temp_max = 8500;

    float bme_hum_min = 0.0;
    float bme_hum_max = 100.0;

    uint32_t bme_press_min = 3000000;
    uint32_t bme_press_max = 11000000;

    // Compensate the raw temperature data
    var1 = ((((adc_T >> 3) - ((int32_t)calib.dig_T1 << 1))) * ((int32_t)calib.dig_T2)) >> 11;
    var2 = (((((adc_T >> 4) - ((int32_t)calib.dig_T1)) * ((adc_T >> 4) - ((int32_t)calib.dig_T1))) >> 12) * ((int32_t)calib.dig_T3)) >> 14;
    t_fine = var1 + var2;
    T = (t_fine * 5 + 128) >> 8;
    bme_temp = T / 100.0f;
    if (bme_temp < bme_temp_min)
    {
        bme_temp = bme_temp_min;
    }
    else if (bme_temp > bme_temp_max)
    {
        bme_temp = bme_temp_max;
    }

    // Compensate the raw humidity data
    int32_t v_x1_u32r;
    v_x1_u32r = (t_fine - ((int32_t)76800));

    v_x1_u32r = (((((adc_H << 14) - (((int32_t)calib.dig_H4) << 20) - (((int32_t)calib.dig_H5) * v_x1_u32r)) +
                   ((int32_t)16384)) >> 15) * (((((((v_x1_u32r * ((int32_t)calib.dig_H6)) >> 10) *
                   (((v_x1_u32r * ((int32_t)calib.dig_H3)) >> 11) + ((int32_t)32768))) >> 10) +
                   ((int32_t)2097152)) * ((int32_t)calib.dig_H2) + 8192) >> 14));

    v_x1_u32r = (v_x1_u32r - (((((v_x1_u32r >> 15) * (v_x1_u32r >> 15)) >> 7) * ((int32_t)calib.dig_H1)) >> 4));

    v_x1_u32r = (v_x1_u32r < 0 ? 0 : v_x1_u32r);
    v_x1_u32r = (v_x1_u32r > 419430400 ? 419430400 : v_x1_u32r);

    bme_hum = (float)(v_x1_u32r >> 12) / 1024.0f;

    // Compensate the raw bme_pressure data
    var1 = (((int32_t)t_fine) / 2) - (int32_t)64000;
    var2 = (((var1 / 4) * (var1 / 4)) / 2048) * ((int32_t)calib.dig_P6);
    var2 = var2 + ((var1 * ((int32_t)calib.dig_P5)) * 2);
    var2 = (var2 / 4) + (((int32_t)calib.dig_P4) * 65536);
    var3 = (calib.dig_P3 * (((var1 / 4) * (var1 / 4)) / 8192)) / 8;
    var4 = (((int32_t)calib.dig_P2) * var1) / 2;
    var1 = (var3 + var4) / 262144;
    var1 = (((32768 + var1)) * ((int32_t)calib.dig_P1)) / 32768;
    /* Avoid exception caused by division by zero */
    if (var1)
    {
        var5 = (uint32_t)((uint32_t)1048576) - adc_P;
        bme_press = ((uint32_t)(var5 - (uint32_t)(var2 / 4096))) * 3125;

        if (bme_press < 0x80000000)
        {
            bme_press = (bme_press * 2) / ((uint32_t)var1);
        }
        else
        {
            bme_press = (bme_press / (uint32_t)var1) * 2;
        }

        var1 = (((int32_t)calib.dig_P9) * ((int32_t)(((bme_press / 8) * (bme_press / 8)) / 8192))) / 4096;
        var2 = (((int32_t)(bme_press / 4)) * ((int32_t)calib.dig_P8)) / 8192;
        bme_press = (uint32_t)((int32_t)bme_press + ((var1 + var2 + calib.dig_P7) / 16));

        if (bme_press < bme_press_min)
        {
            bme_press = bme_press_min;
        }
        else if (bme_press > bme_press_max)
        {
            bme_press = bme_press_max;
        }
    }
    else
    {
        bme_press = bme_press_min;
    }

}
